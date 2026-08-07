from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from privacy_qc.identity import build_reference_gallery, compare_candidate_image
from privacy_qc.models import FaceModelError, OpenCVFacePipeline

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / ".local" / "models"
FIXTURES = ROOT / "fixtures" / "phase2"


def _pipeline() -> OpenCVFacePipeline:
    return OpenCVFacePipeline(
        MODELS / "face_detection_yunet_2023mar.onnx",
        MODELS / "face_recognition_sface_2021dec.onnx",
        score_threshold=0.9,
        nms_threshold=0.3,
        top_k=5000,
    )


def test_missing_model_file_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FaceModelError, match="model file is missing"):
        OpenCVFacePipeline(
            tmp_path / "missing-yunet.onnx",
            tmp_path / "missing-sface.onnx",
            score_threshold=0.9,
            nms_threshold=0.3,
            top_k=5000,
        )


def test_reviewed_yunet_and_sface_pipeline_generates_finite_embedding() -> None:
    pipeline = _pipeline()
    image = cv2.imread(str(FIXTURES / "reference_gallery" / "front.png"))

    detections = pipeline.detect(image)
    feature = pipeline.embedding(image, detections[0])

    assert len(detections) == 1
    assert len(detections[0].landmarks) == 5
    assert detections[0].confidence >= 0.9
    assert feature.shape == (1, 128)
    assert feature.dtype == np.float32
    assert np.isfinite(feature).all()


def test_real_models_build_multi_reference_profile_and_candidate_evidence() -> None:
    pipeline = _pipeline()
    gallery = build_reference_gallery(
        FIXTURES / "reference_gallery",
        pipeline,
        minimum_face_size=80,
        minimum_laplacian_variance=50.0,
    )

    candidate = compare_candidate_image(
        FIXTURES / "candidates" / "same_identity.png",
        pipeline,
        gallery.profile,
        top_k=2,
    )

    assert len(gallery.profile.references) == 2
    assert candidate.evidence is not None
    assert len(candidate.evidence.per_reference) == 2
    assert np.isfinite(candidate.evidence.max_similarity)
    assert np.isfinite(candidate.evidence.centroid_similarity)


def test_real_yunet_rejects_no_face_and_multiple_faces_without_guessing() -> None:
    pipeline = _pipeline()

    blank = cv2.imread(str(FIXTURES / "candidates" / "no_face.png"))
    multiple = cv2.imread(str(FIXTURES / "candidates" / "multiple_faces.png"))

    assert pipeline.detect(blank) == ()
    assert len(pipeline.detect(multiple)) == 2
