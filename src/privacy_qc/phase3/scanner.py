"""Single-decode-path orchestration for Phase 3 face evidence scanning."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from privacy_qc.detection import FaceDetection
from privacy_qc.identity import IdentityProfile, compare_embedding
from privacy_qc.models import FaceAlignmentError, FaceEmbeddingError
from privacy_qc.phase3.domain import (
    FaceObservation,
    FrameObservation,
    FrameScanStatus,
    Phase3Failure,
    Phase3FailureStage,
    Phase3ScanResult,
)
from privacy_qc.video import AnalysisStatus, FrameRecord, scan_video


class VideoFacePipeline(Protocol):
    def detect(self, image: NDArray[np.uint8]) -> tuple[FaceDetection, ...]: ...

    def embedding(
        self, image: NDArray[np.uint8], detection: FaceDetection
    ) -> NDArray[np.float32]: ...


def scan_full_frame_identity(
    video_path: str | Path,
    pipeline: VideoFacePipeline,
    profile: IdentityProfile,
    *,
    detector_score_threshold: float,
    candidate_threshold: float,
    comparison_top_k: int,
    screenshots_enabled: bool,
    screenshot_directory: Path | None = None,
) -> Phase3ScanResult:
    """Scan each PyAV-emitted frame once through the Phase 1 observer seam."""
    if (
        not math.isfinite(detector_score_threshold)
        or detector_score_threshold < 0.0
        or detector_score_threshold > 1.0
    ):
        raise ValueError("detector_score_threshold must be finite and between 0.0 and 1.0")
    if (
        not math.isfinite(candidate_threshold)
        or candidate_threshold < -1.0
        or candidate_threshold > 1.0
    ):
        raise ValueError("candidate_threshold must be finite and between -1.0 and 1.0")
    if (
        not isinstance(comparison_top_k, int)
        or isinstance(comparison_top_k, bool)
        or comparison_top_k <= 0
    ):
        raise ValueError("comparison_top_k must be a positive integer")
    frames: list[FrameObservation] = []
    failures: list[Phase3Failure] = []
    if screenshots_enabled:
        if screenshot_directory is None:
            raise ValueError("screenshot_directory is required when screenshots are enabled")
        screenshot_directory.mkdir(parents=True, exist_ok=True)

    def observe(frame: av.VideoFrame, record: FrameRecord) -> None:
        observation = _observe_frame(
            frame,
            record,
            pipeline,
            profile,
            candidate_threshold=candidate_threshold,
            comparison_top_k=comparison_top_k,
            screenshots_enabled=screenshots_enabled,
            screenshot_directory=screenshot_directory,
        )
        frames.append(observation)
        failures.extend(observation.failures)

    manifest = scan_video(video_path, frame_observer=observe)
    return Phase3ScanResult.finalize(
        input_path=video_path,
        frame_manifest=manifest,
        frames=frames,
        failures=failures,
        detector_score_threshold=detector_score_threshold,
        candidate_metric="max_similarity",
        candidate_threshold=candidate_threshold,
        comparison_top_k=comparison_top_k,
        screenshots_enabled=screenshots_enabled,
    )


def _observe_frame(
    frame: av.VideoFrame,
    record: FrameRecord,
    pipeline: VideoFacePipeline,
    profile: IdentityProfile,
    *,
    candidate_threshold: float,
    comparison_top_k: int,
    screenshots_enabled: bool,
    screenshot_directory: Path | None,
) -> FrameObservation:
    if record.analysis_status is not AnalysisStatus.PHASE1_COMPLETE:
        failure = Phase3Failure(
            Phase3FailureStage.PHASE1,
            "Phase 1 frame accounting was incomplete; identity analysis was not valid",
            record.frame_index,
        )
        return FrameObservation(record, FrameScanStatus.PHASE3_FAILED, None, (), (failure,))
    try:
        image = frame.to_ndarray(format="bgr24")
    except Exception as exc:
        failure = Phase3Failure(
            Phase3FailureStage.FRAME_CONVERSION,
            f"Unable to convert decoded frame to BGR: {exc}",
            record.frame_index,
        )
        return FrameObservation(record, FrameScanStatus.PHASE3_FAILED, None, (), (failure,))

    try:
        detections = pipeline.detect(image)
    except Exception as exc:
        failure = Phase3Failure(
            Phase3FailureStage.DETECTION,
            f"YuNet detection failed: {exc}",
            record.frame_index,
        )
        return FrameObservation(record, FrameScanStatus.PHASE3_FAILED, None, (), (failure,))

    faces = tuple(
        _observe_face(
            image,
            record.frame_index,
            face_index,
            detection,
            pipeline,
            profile,
            candidate_threshold=candidate_threshold,
            comparison_top_k=comparison_top_k,
            screenshots_enabled=screenshots_enabled,
            screenshot_directory=screenshot_directory,
        )
        for face_index, detection in enumerate(detections)
    )
    failures = tuple(face.failure for face in faces if face.failure is not None)
    return FrameObservation(
        frame=record,
        status=(FrameScanStatus.PHASE3_COMPLETE if not failures else FrameScanStatus.PHASE3_FAILED),
        face_count=len(detections),
        faces=faces,
        failures=failures,
    )


def _observe_face(
    image: NDArray[np.uint8],
    frame_index: int,
    face_index: int,
    detection: FaceDetection,
    pipeline: VideoFacePipeline,
    profile: IdentityProfile,
    *,
    candidate_threshold: float,
    comparison_top_k: int,
    screenshots_enabled: bool,
    screenshot_directory: Path | None,
) -> FaceObservation:
    validation_error = _validate_detection(detection)
    if validation_error is not None:
        failure = Phase3Failure(
            Phase3FailureStage.DETECTION, validation_error, frame_index, face_index
        )
        return _failed_face(face_index, detection, candidate_threshold, failure)
    try:
        embedding = pipeline.embedding(image, detection)
    except FaceAlignmentError as exc:
        failure = Phase3Failure(Phase3FailureStage.ALIGNMENT, str(exc), frame_index, face_index)
        return _failed_face(face_index, detection, candidate_threshold, failure)
    except FaceEmbeddingError as exc:
        failure = Phase3Failure(Phase3FailureStage.EMBEDDING, str(exc), frame_index, face_index)
        return _failed_face(face_index, detection, candidate_threshold, failure)
    except Exception as exc:
        failure = Phase3Failure(
            Phase3FailureStage.EMBEDDING,
            f"SFace processing failed: {exc}",
            frame_index,
            face_index,
        )
        return _failed_face(face_index, detection, candidate_threshold, failure)
    try:
        evidence = compare_embedding(profile, embedding, top_k=comparison_top_k)
    except Exception as exc:
        failure = Phase3Failure(
            Phase3FailureStage.COMPARISON,
            f"Identity comparison failed: {exc}",
            frame_index,
            face_index,
        )
        return _failed_face(face_index, detection, candidate_threshold, failure)

    retained = evidence.max_similarity >= candidate_threshold
    screenshot_path = None
    failure = None
    if retained and screenshots_enabled:
        assert screenshot_directory is not None
        filename = f"frame_{frame_index:06d}_face_{face_index:02d}.png"
        destination = screenshot_directory / filename
        try:
            _write_screenshot(destination, image, detection)
            screenshot_path = str(Path("screenshots") / filename)
        except Exception as exc:
            failure = Phase3Failure(
                Phase3FailureStage.SCREENSHOT,
                f"Candidate screenshot write failed: {exc}",
                frame_index,
                face_index,
            )
    return FaceObservation(
        face_index=face_index,
        detection=detection,
        identity=evidence,
        candidate_metric="max_similarity",
        candidate_threshold=candidate_threshold,
        retained_as_candidate=retained,
        screenshot_path=screenshot_path,
        failure=failure,
    )


def _failed_face(
    face_index: int,
    detection: FaceDetection,
    candidate_threshold: float,
    failure: Phase3Failure,
) -> FaceObservation:
    return FaceObservation(
        face_index=face_index,
        detection=detection,
        identity=None,
        candidate_metric="max_similarity",
        candidate_threshold=candidate_threshold,
        retained_as_candidate=False,
        failure=failure,
    )


def _validate_detection(detection: FaceDetection) -> str | None:
    values = (*detection.bounding_box, *(value for point in detection.landmarks for value in point))
    if not all(math.isfinite(value) for value in (*values, detection.confidence)):
        return "YuNet returned non-finite detection evidence"
    if detection.width <= 0 or detection.height <= 0:
        return "YuNet returned a non-positive face bounding box"
    return None


def _write_screenshot(path: Path, image: NDArray[np.uint8], detection: FaceDetection) -> None:
    screenshot = image.copy()
    x, y, width, height = detection.bounding_box
    start = (int(round(x)), int(round(y)))
    end = (int(round(x + width)), int(round(y + height)))
    cv2.rectangle(screenshot, start, end, (0, 255, 255), 2)
    if not cv2.imwrite(str(path), screenshot, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise OSError(f"OpenCV could not write {path}")
