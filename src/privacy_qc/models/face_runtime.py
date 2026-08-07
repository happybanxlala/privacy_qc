"""Thin fail-closed wrappers around OpenCV YuNet and SFace."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from privacy_qc.detection import FaceDetection

ImageArray = NDArray[np.uint8]
EmbeddingArray = NDArray[np.float32]


class FaceModelError(RuntimeError):
    """Raised when a reviewed face model cannot load or complete inference."""


class FaceDetectionError(FaceModelError):
    """Raised when YuNet cannot produce valid detection evidence."""


class FaceAlignmentError(FaceModelError):
    """Raised when SFace alignCrop cannot produce an aligned face."""


class FaceEmbeddingError(FaceModelError):
    """Raised when SFace cannot produce a valid feature vector."""


class OpenCVFacePipeline:
    """YuNet detection followed by SFace alignCrop and feature extraction."""

    def __init__(
        self,
        yunet_path: str | Path,
        sface_path: str | Path,
        *,
        score_threshold: float,
        nms_threshold: float,
        top_k: int,
    ) -> None:
        self.yunet_path = Path(yunet_path)
        self.sface_path = Path(sface_path)
        for label, path in (("YuNet", self.yunet_path), ("SFace", self.sface_path)):
            if not path.is_file():
                raise FaceModelError(f"{label} model file is missing: {path}")
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                (320, 320),
                score_threshold,
                nms_threshold,
                top_k,
            )
            self._recognizer = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
        except cv2.error as exc:
            raise FaceModelError(f"Unable to load YuNet/SFace models: {exc}") from exc

    def detect(self, image: ImageArray) -> tuple[FaceDetection, ...]:
        """Return all YuNet detections for one decoded BGR image."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise FaceDetectionError("YuNet requires a three-channel BGR image")
        height, width = image.shape[:2]
        if height <= 0 or width <= 0:
            raise FaceDetectionError("YuNet received an empty image")
        try:
            self._detector.setInputSize((width, height))
            _, rows = self._detector.detect(image)
        except cv2.error as exc:
            raise FaceDetectionError(f"YuNet inference failed: {exc}") from exc
        if rows is None:
            return ()

        detections: list[FaceDetection] = []
        for row in np.asarray(rows):
            if row.size != 15 or not np.isfinite(row).all():
                raise FaceDetectionError(
                    "YuNet returned malformed or non-finite detection evidence"
                )
            detections.append(
                FaceDetection(
                    bounding_box=tuple(float(value) for value in row[0:4]),
                    landmarks=tuple(
                        (float(row[index]), float(row[index + 1])) for index in range(4, 14, 2)
                    ),
                    confidence=float(row[14]),
                )
            )
        return tuple(detections)

    def embedding(self, image: ImageArray, detection: FaceDetection) -> EmbeddingArray:
        """Align with SFace alignCrop and return its finite float32 feature."""
        face_row = np.asarray(detection.as_yunet_row(), dtype=np.float32)
        try:
            aligned = self._recognizer.alignCrop(image, face_row)
        except cv2.error as exc:
            raise FaceAlignmentError(f"SFace alignment failed: {exc}") from exc
        if aligned is None or not isinstance(aligned, np.ndarray) or aligned.size == 0:
            raise FaceAlignmentError("SFace alignment returned no image")
        try:
            feature = self._recognizer.feature(aligned)
        except cv2.error as exc:
            raise FaceEmbeddingError(f"SFace feature extraction failed: {exc}") from exc
        if feature is None:
            raise FaceEmbeddingError("SFace feature extraction returned no embedding")
        embedding = np.asarray(feature, dtype=np.float32)
        if embedding.shape != (1, 128):
            raise FaceEmbeddingError(
                f"SFace returned embedding shape {embedding.shape}; expected (1, 128)"
            )
        if not np.isfinite(embedding).all():
            raise FaceEmbeddingError("SFace returned a non-finite embedding")
        return embedding.copy()
