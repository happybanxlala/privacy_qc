from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from privacy_qc.detection import FaceDetection
from privacy_qc.identity import (
    GalleryError,
    ImageRejectionReason,
    build_reference_gallery,
    compare_candidate_image,
)
from privacy_qc.models import FaceAlignmentError, FaceDetectionError, FaceEmbeddingError


def _detection(size: float = 40.0) -> FaceDetection:
    return FaceDetection(
        bounding_box=(10.0, 10.0, size, size),
        landmarks=((20, 22), (40, 22), (30, 30), (22, 40), (38, 40)),
        confidence=0.95,
    )


class FakePipeline:
    def __init__(
        self,
        *,
        detections: tuple[FaceDetection, ...] = (_detection(),),
        feature: np.ndarray | None = None,
        detect_error: Exception | None = None,
        embedding_error: Exception | None = None,
    ) -> None:
        self.detections = detections
        self.feature = feature if feature is not None else np.asarray([[1.0, 0.0]], np.float32)
        self.detect_error = detect_error
        self.embedding_error = embedding_error

    def detect(self, image: np.ndarray) -> tuple[FaceDetection, ...]:
        del image
        if self.detect_error is not None:
            raise self.detect_error
        return self.detections

    def embedding(self, image: np.ndarray, detection: FaceDetection) -> np.ndarray:
        del image, detection
        if self.embedding_error is not None:
            raise self.embedding_error
        return self.feature


def _image(path: Path, value: int = 127) -> None:
    pixels = np.full((80, 80, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), pixels)


def _gallery(path: Path, pipeline: FakePipeline, *, size: int = 1, blur: float = 0.0):
    return build_reference_gallery(
        path,
        pipeline,
        minimum_face_size=size,
        minimum_laplacian_variance=blur,
    )


def test_valid_single_face_reference_is_accepted(tmp_path: Path) -> None:
    _image(tmp_path / "front.png")

    gallery = _gallery(tmp_path, FakePipeline())

    assert [item.image for item in gallery.accepted] == ["front.png"]
    assert gallery.rejected == ()
    assert gallery.profile.references[0].reference == "front.png"


@pytest.mark.parametrize(
    ("pipeline", "reason"),
    [
        (FakePipeline(detections=()), ImageRejectionReason.NO_FACE),
        (
            FakePipeline(detections=(_detection(), _detection())),
            ImageRejectionReason.MULTIPLE_FACES,
        ),
        (
            FakePipeline(detect_error=FaceDetectionError("detector unavailable")),
            ImageRejectionReason.DETECTION_FAILURE,
        ),
        (
            FakePipeline(embedding_error=FaceAlignmentError("align failed")),
            ImageRejectionReason.ALIGNMENT_FAILURE,
        ),
        (
            FakePipeline(embedding_error=FaceEmbeddingError("feature failed")),
            ImageRejectionReason.EMBEDDING_FAILURE,
        ),
        (
            FakePipeline(feature=np.asarray([[np.nan, 0]], dtype=np.float32)),
            ImageRejectionReason.INVALID_EMBEDDING,
        ),
    ],
)
def test_reference_failures_are_explicit(
    tmp_path: Path, pipeline: FakePipeline, reason: ImageRejectionReason
) -> None:
    _image(tmp_path / "reference.png")

    with pytest.raises(GalleryError) as raised:
        _gallery(tmp_path, pipeline)

    assert raised.value.outcomes[0].reason is reason


def test_corrupt_and_unsupported_references_are_not_silent(tmp_path: Path) -> None:
    (tmp_path / "corrupt.png").write_bytes(b"broken")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")

    with pytest.raises(GalleryError) as raised:
        _gallery(tmp_path, FakePipeline())

    reasons = {outcome.image: outcome.reason for outcome in raised.value.outcomes}
    assert reasons == {
        "corrupt.png": ImageRejectionReason.UNREADABLE_IMAGE,
        "notes.txt": ImageRejectionReason.UNSUPPORTED_IMAGE,
    }


def test_too_small_and_blurred_references_are_rejected(tmp_path: Path) -> None:
    _image(tmp_path / "small.png")

    with pytest.raises(GalleryError) as small:
        _gallery(tmp_path, FakePipeline(detections=(_detection(20),)), size=40)
    assert small.value.outcomes[0].reason is ImageRejectionReason.FACE_TOO_SMALL

    with pytest.raises(GalleryError) as blurred:
        _gallery(tmp_path, FakePipeline(), blur=1.0)
    assert blurred.value.outcomes[0].reason is ImageRejectionReason.FACE_TOO_BLURRED


def test_gallery_ordering_is_deterministic_and_invalid_files_remain_visible(tmp_path: Path) -> None:
    _image(tmp_path / "Z.png")
    _image(tmp_path / "a.png")
    (tmp_path / "middle.txt").write_text("unsupported", encoding="utf-8")

    gallery = _gallery(tmp_path, FakePipeline())

    assert [outcome.image for outcome in gallery.outcomes] == ["a.png", "middle.txt", "Z.png"]
    assert [reference.reference for reference in gallery.profile.references] == ["a.png", "Z.png"]
    assert gallery.rejected[0].reason is ImageRejectionReason.UNSUPPORTED_IMAGE


def test_candidate_validation_returns_evidence_or_unscorable(tmp_path: Path) -> None:
    _image(tmp_path / "reference.png")
    gallery = _gallery(tmp_path, FakePipeline())
    candidate = tmp_path / "candidate.png"
    _image(candidate)

    valid = compare_candidate_image(candidate, FakePipeline(), gallery.profile, top_k=1)
    no_face = compare_candidate_image(
        candidate, FakePipeline(detections=()), gallery.profile, top_k=1
    )
    ambiguous = compare_candidate_image(
        candidate,
        FakePipeline(detections=(_detection(), _detection())),
        gallery.profile,
        top_k=1,
    )
    candidate.write_bytes(b"corrupt")
    corrupt = compare_candidate_image(candidate, FakePipeline(), gallery.profile, top_k=1)

    assert valid.evidence is not None
    assert no_face.outcome.reason is ImageRejectionReason.NO_FACE
    assert ambiguous.outcome.reason is ImageRejectionReason.MULTIPLE_FACES
    assert corrupt.outcome.reason is ImageRejectionReason.UNREADABLE_IMAGE
