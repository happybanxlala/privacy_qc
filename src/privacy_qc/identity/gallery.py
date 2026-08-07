"""Deterministic validation of static reference and candidate images."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from privacy_qc.detection import FaceDetection
from privacy_qc.identity.comparison import SimilarityEvidence, compare_embedding
from privacy_qc.identity.domain import IdentityProfile, ProfileError, ReferenceEmbedding
from privacy_qc.models import FaceAlignmentError, FaceDetectionError, FaceEmbeddingError

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


class GalleryError(RuntimeError):
    """Fatal gallery/profile setup error."""

    def __init__(self, message: str, outcomes: tuple[ImageOutcome, ...] = ()) -> None:
        super().__init__(message)
        self.outcomes = outcomes


class ImageRejectionReason(str, Enum):
    NOT_REGULAR_FILE = "NOT_REGULAR_FILE"
    UNSUPPORTED_IMAGE = "UNSUPPORTED_IMAGE"
    UNREADABLE_IMAGE = "UNREADABLE_IMAGE"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    FACE_TOO_SMALL = "FACE_TOO_SMALL"
    FACE_TOO_BLURRED = "FACE_TOO_BLURRED"
    DETECTION_FAILURE = "DETECTION_FAILURE"
    ALIGNMENT_FAILURE = "ALIGNMENT_FAILURE"
    EMBEDDING_FAILURE = "EMBEDDING_FAILURE"
    INVALID_EMBEDDING = "INVALID_EMBEDDING"


class FacePipeline(Protocol):
    def detect(self, image: NDArray[np.uint8]) -> tuple[FaceDetection, ...]: ...

    def embedding(
        self, image: NDArray[np.uint8], detection: FaceDetection
    ) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class ImageOutcome:
    image: str
    accepted: bool
    reason: ImageRejectionReason | None = None
    message: str | None = None
    detected_face_count: int | None = None
    detection: FaceDetection | None = None
    laplacian_variance: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "status": "ACCEPTED" if self.accepted else "REJECTED",
            "reason": self.reason.value if self.reason is not None else None,
            "message": self.message,
            "detected_face_count": self.detected_face_count,
            "detection": self.detection.as_dict() if self.detection is not None else None,
            "laplacian_variance": self.laplacian_variance,
        }


@dataclass(frozen=True)
class GalleryResult:
    outcomes: tuple[ImageOutcome, ...]
    profile: IdentityProfile

    @property
    def accepted(self) -> tuple[ImageOutcome, ...]:
        return tuple(outcome for outcome in self.outcomes if outcome.accepted)

    @property
    def rejected(self) -> tuple[ImageOutcome, ...]:
        return tuple(outcome for outcome in self.outcomes if not outcome.accepted)

    def as_dict(self) -> dict[str, Any]:
        return {
            "considered": len(self.outcomes),
            "accepted": [outcome.as_dict() for outcome in self.accepted],
            "rejected": [outcome.as_dict() for outcome in self.rejected],
            "reference_embedding_count": len(self.profile.references),
        }


@dataclass(frozen=True)
class CandidateResult:
    image: str
    outcome: ImageOutcome
    evidence: SimilarityEvidence | None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "candidate": self.image,
            "status": "SIMILARITY_EVIDENCE" if self.evidence is not None else "UNSCORABLE",
            "validation": self.outcome.as_dict(),
        }
        if self.evidence is not None:
            result.update(self.evidence.as_dict())
        return result


def ordered_directory_entries(path: str | Path) -> tuple[Path, ...]:
    """List every immediate entry in a stable case-insensitive order."""
    directory = Path(path)
    if not directory.is_dir():
        raise GalleryError(f"Directory does not exist or is not a directory: {directory}")
    try:
        return tuple(
            sorted(directory.iterdir(), key=lambda item: (item.name.casefold(), item.name))
        )
    except OSError as exc:
        raise GalleryError(f"Unable to list directory {directory}: {exc}") from exc


def build_reference_gallery(
    directory: str | Path,
    pipeline: FacePipeline,
    *,
    minimum_face_size: int,
    minimum_laplacian_variance: float,
) -> GalleryResult:
    """Validate all gallery entries and retain each usable feature independently."""
    outcomes: list[ImageOutcome] = []
    references: list[ReferenceEmbedding] = []
    for path in ordered_directory_entries(directory):
        outcome, embedding = _analyse_image(
            path,
            pipeline,
            minimum_face_size=minimum_face_size,
            minimum_laplacian_variance=minimum_laplacian_variance,
        )
        outcomes.append(outcome)
        if outcome.accepted and embedding is not None and outcome.detection is not None:
            try:
                references.append(
                    ReferenceEmbedding(
                        reference=path.name,
                        embedding=embedding,
                        detection=outcome.detection,
                        laplacian_variance=float(outcome.laplacian_variance),
                    )
                )
            except ProfileError as exc:
                outcomes[-1] = ImageOutcome(
                    image=path.name,
                    accepted=False,
                    reason=ImageRejectionReason.INVALID_EMBEDDING,
                    message=str(exc),
                    detected_face_count=1,
                    detection=outcome.detection,
                    laplacian_variance=outcome.laplacian_variance,
                )
    if not references:
        raise GalleryError("Reference Gallery contains zero usable references", tuple(outcomes))
    return GalleryResult(tuple(outcomes), IdentityProfile(tuple(references)))


def compare_candidate_image(
    path: str | Path,
    pipeline: FacePipeline,
    profile: IdentityProfile,
    *,
    top_k: int,
) -> CandidateResult:
    """Validate one static candidate and return evidence or an explicit unscorable state."""
    image_path = Path(path)
    outcome, embedding = _analyse_image(
        image_path,
        pipeline,
        minimum_face_size=None,
        minimum_laplacian_variance=None,
    )
    if not outcome.accepted or embedding is None:
        return CandidateResult(image_path.name, outcome, None)
    try:
        evidence = compare_embedding(profile, embedding, top_k=top_k)
    except ProfileError as exc:
        failed = ImageOutcome(
            image=image_path.name,
            accepted=False,
            reason=ImageRejectionReason.INVALID_EMBEDDING,
            message=str(exc),
            detected_face_count=1,
            detection=outcome.detection,
        )
        return CandidateResult(image_path.name, failed, None)
    return CandidateResult(image_path.name, outcome, evidence)


def _analyse_image(
    path: Path,
    pipeline: FacePipeline,
    *,
    minimum_face_size: int | None,
    minimum_laplacian_variance: float | None,
) -> tuple[ImageOutcome, NDArray[np.float32] | None]:
    if not path.is_file():
        return _rejected(path, ImageRejectionReason.NOT_REGULAR_FILE), None
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        return _rejected(path, ImageRejectionReason.UNSUPPORTED_IMAGE), None
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error) as exc:
        return _rejected(path, ImageRejectionReason.UNREADABLE_IMAGE, str(exc)), None
    if image is None or image.size == 0:
        return _rejected(path, ImageRejectionReason.UNREADABLE_IMAGE), None
    try:
        detections = pipeline.detect(image)
    except FaceDetectionError as exc:
        return _rejected(path, ImageRejectionReason.DETECTION_FAILURE, str(exc)), None
    if not detections:
        return _rejected(path, ImageRejectionReason.NO_FACE, detected_face_count=0), None
    if len(detections) != 1:
        return _rejected(
            path,
            ImageRejectionReason.MULTIPLE_FACES,
            detected_face_count=len(detections),
        ), None
    detection = detections[0]
    if minimum_face_size is not None and min(detection.width, detection.height) < minimum_face_size:
        return (
            _rejected(
                path,
                ImageRejectionReason.FACE_TOO_SMALL,
                f"face width and height must each be >= {minimum_face_size} pixels",
                detection,
            ),
            None,
        )
    variance = _laplacian_variance(image, detection)
    if variance is None:
        return _rejected(
            path,
            ImageRejectionReason.DETECTION_FAILURE,
            "detected bounding box has no valid image area",
            detection,
        ), None
    if minimum_laplacian_variance is not None and variance < minimum_laplacian_variance:
        return (
            _rejected(
                path,
                ImageRejectionReason.FACE_TOO_BLURRED,
                f"face Laplacian variance must be >= {minimum_laplacian_variance}",
                detection,
                variance,
            ),
            None,
        )
    try:
        embedding = pipeline.embedding(image, detection)
    except FaceAlignmentError as exc:
        return _rejected(
            path, ImageRejectionReason.ALIGNMENT_FAILURE, str(exc), detection, variance
        ), None
    except FaceEmbeddingError as exc:
        return _rejected(
            path, ImageRejectionReason.EMBEDDING_FAILURE, str(exc), detection, variance
        ), None
    return ImageOutcome(
        path.name,
        True,
        detected_face_count=1,
        detection=detection,
        laplacian_variance=variance,
    ), embedding


def _laplacian_variance(image: NDArray[np.uint8], detection: FaceDetection) -> float | None:
    x, y, width, height = detection.bounding_box
    left = max(0, int(np.floor(x)))
    top = max(0, int(np.floor(y)))
    right = min(image.shape[1], int(np.ceil(x + width)))
    bottom = min(image.shape[0], int(np.ceil(y + height)))
    if right <= left or bottom <= top:
        return None
    grayscale = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grayscale, cv2.CV_64F).var())


def _rejected(
    path: Path,
    reason: ImageRejectionReason,
    message: str | None = None,
    detection: FaceDetection | None = None,
    variance: float | None = None,
    detected_face_count: int | None = None,
) -> ImageOutcome:
    return ImageOutcome(
        image=path.name,
        accepted=False,
        reason=reason,
        message=message,
        detected_face_count=(1 if detection is not None else detected_face_count),
        detection=detection,
        laplacian_variance=variance,
    )
