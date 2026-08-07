from __future__ import annotations

import csv
import json
import socket
from pathlib import Path

import numpy as np
import pytest

from privacy_qc.detection import FaceDetection
from privacy_qc.identity import IdentityProfile, ReferenceEmbedding, build_reference_gallery
from privacy_qc.models import FaceAlignmentError, OpenCVFacePipeline
from privacy_qc.phase3 import Phase3FailureStage, Phase3Status, scan_full_frame_identity
from privacy_qc.reporting import Phase3ReportError, write_phase3_report
from privacy_qc.video import ScanStatus

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "fixtures" / "phase1" / "hard_cut.nut"
GOLDEN_VIDEO = ROOT / "fixtures" / "phase3" / "clear_frame_100.nut"
MODELS = ROOT / ".local" / "models"

DETECTION_A = FaceDetection(
    bounding_box=(4.0, 4.0, 20.0, 20.0),
    landmarks=((8, 10), (18, 10), (13, 14), (9, 20), (17, 20)),
    confidence=0.91,
)
DETECTION_B = FaceDetection(
    bounding_box=(30.0, 4.0, 20.0, 20.0),
    landmarks=((34, 10), (44, 10), (39, 14), (35, 20), (43, 20)),
    confidence=0.82,
)


def _profile() -> IdentityProfile:
    return IdentityProfile(
        (
            ReferenceEmbedding(
                "target.png",
                np.asarray([1.0, 0.0], dtype=np.float32),
                DETECTION_A,
                100.0,
            ),
        )
    )


class FakeVideoPipeline:
    def __init__(
        self,
        detections: tuple[FaceDetection, ...] = (DETECTION_A,),
        *,
        feature_a: tuple[float, float] = (1.0, 0.0),
        fail_detection_call: int | None = None,
        fail_second_face: bool = False,
    ) -> None:
        self.detections = detections
        self.feature_a = feature_a
        self.fail_detection_call = fail_detection_call
        self.fail_second_face = fail_second_face
        self.detect_calls = 0
        self.embedding_calls: list[FaceDetection] = []

    def detect(self, image: np.ndarray) -> tuple[FaceDetection, ...]:
        del image
        self.detect_calls += 1
        if self.detect_calls == self.fail_detection_call:
            raise RuntimeError("injected detector failure")
        return self.detections

    def embedding(self, image: np.ndarray, detection: FaceDetection) -> np.ndarray:
        del image
        self.embedding_calls.append(detection)
        if self.fail_second_face and detection is DETECTION_B:
            raise FaceAlignmentError("injected alignment failure")
        feature = self.feature_a if detection is DETECTION_A else (0.0, 1.0)
        return np.asarray([feature], dtype=np.float32)


def _scan(
    pipeline: FakeVideoPipeline,
    tmp_path: Path,
    *,
    threshold: float = 0.5,
    screenshots: bool = False,
):
    return scan_full_frame_identity(
        VIDEO,
        pipeline,
        _profile(),
        detector_score_threshold=0.4,
        candidate_threshold=threshold,
        comparison_top_k=1,
        screenshots_enabled=screenshots,
        screenshot_directory=tmp_path / "screenshots",
    )


def test_every_decoder_frame_enters_phase3_exactly_once_without_sampling(tmp_path: Path) -> None:
    pipeline = FakeVideoPipeline(detections=())

    result = _scan(pipeline, tmp_path)

    assert result.status is Phase3Status.PHASE3_SCAN_COMPLETE
    assert result.frame_manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    assert result.frame_manifest.decoded_frames == 6
    assert result.processed_frames == 6
    assert result.completed_frames == 6
    assert result.coverage == 1.0
    assert pipeline.detect_calls == 6
    assert [frame.frame.frame_index for frame in result.frames] == list(range(6))
    assert all(frame.face_count == 0 and frame.faces == () for frame in result.frames)


def test_every_face_in_multi_face_frames_gets_independent_evidence(tmp_path: Path) -> None:
    pipeline = FakeVideoPipeline((DETECTION_A, DETECTION_B))

    result = _scan(pipeline, tmp_path)

    assert result.status is Phase3Status.PHASE3_SCAN_COMPLETE
    assert len(pipeline.embedding_calls) == 12
    assert all(frame.face_count == 2 and len(frame.faces) == 2 for frame in result.frames)
    assert all(frame.faces[0].retained_as_candidate for frame in result.frames)
    assert all(not frame.faces[1].retained_as_candidate for frame in result.frames)
    assert all(frame.faces[0].identity is not None for frame in result.frames)
    assert all(frame.faces[1].identity is not None for frame in result.frames)


def test_detector_failure_is_not_converted_to_zero_faces(tmp_path: Path) -> None:
    pipeline = FakeVideoPipeline(fail_detection_call=3)

    result = _scan(pipeline, tmp_path)

    assert result.status is Phase3Status.QC_INCOMPLETE
    assert result.processed_frames == result.frame_manifest.decoded_frames == 6
    assert result.frames[2].face_count is None
    assert result.frames[2].faces == ()
    assert result.frames[2].failures[0].stage is Phase3FailureStage.DETECTION


def test_one_face_alignment_failure_is_preserved_and_fails_closed(tmp_path: Path) -> None:
    pipeline = FakeVideoPipeline((DETECTION_A, DETECTION_B), fail_second_face=True)

    result = _scan(pipeline, tmp_path)

    assert result.status is Phase3Status.QC_INCOMPLETE
    assert all(len(frame.faces) == 2 for frame in result.frames)
    assert all(frame.faces[1].identity is None for frame in result.frames)
    assert all(
        frame.faces[1].failure is not None
        and frame.faces[1].failure.stage is Phase3FailureStage.ALIGNMENT
        for frame in result.frames
    )


def test_invalid_embedding_comparison_failure_is_explicit(tmp_path: Path) -> None:
    pipeline = FakeVideoPipeline(feature_a=(np.nan, 0.0))

    result = _scan(pipeline, tmp_path)

    assert result.status is Phase3Status.QC_INCOMPLETE
    assert all(
        frame.faces[0].failure is not None
        and frame.faces[0].failure.stage is Phase3FailureStage.COMPARISON
        for frame in result.frames
    )


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(0.61, False), (0.6, True), (0.59, True)],
    ids=("below-threshold", "equal-threshold-inclusive", "above-threshold"),
)
def test_candidate_threshold_uses_inclusive_boundary(
    tmp_path: Path, threshold: float, expected: bool
) -> None:
    pipeline = FakeVideoPipeline(feature_a=(0.6, 0.8))

    result = _scan(pipeline, tmp_path, threshold=threshold)

    assert all(
        face.retained_as_candidate is expected for frame in result.frames for face in frame.faces
    )


@pytest.mark.parametrize("threshold", [float("nan"), -1.1, 1.1])
def test_scanner_api_rejects_invalid_candidate_threshold(tmp_path: Path, threshold: float) -> None:
    with pytest.raises(ValueError, match="candidate_threshold"):
        _scan(FakeVideoPipeline(), tmp_path, threshold=threshold)


def test_below_threshold_raw_identity_evidence_remains_in_json_and_csv(tmp_path: Path) -> None:
    pipeline = FakeVideoPipeline(feature_a=(0.6, 0.8))
    result = _scan(pipeline, tmp_path, threshold=0.7)

    artifacts = write_phase3_report(result, tmp_path / "report")
    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    with artifacts.csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert payload["retained_candidate_count"] == 0
    assert len(rows) == 6
    for frame, row in zip(payload["frames"], rows, strict=True):
        face = frame["faces"][0]
        assert face["identity"]["max_similarity"] == pytest.approx(0.6)
        assert face["retained_as_candidate"] is False
        assert int(row["frame_index"]) == frame["frame_index"]
        assert int(row["face_index"]) == face["face_index"]
        assert float(row["max_similarity"]) == pytest.approx(face["identity"]["max_similarity"])
        assert row["retained_as_candidate"] == "false"


def test_retained_candidate_screenshots_have_deterministic_names(tmp_path: Path) -> None:
    result = _scan(FakeVideoPipeline(), tmp_path, screenshots=True)

    assert result.status is Phase3Status.PHASE3_SCAN_COMPLETE
    assert result.frames[0].faces[0].screenshot_path == "screenshots/frame_000000_face_00.png"
    for frame in result.frames:
        screenshot = tmp_path / str(frame.faces[0].screenshot_path)
        assert screenshot.is_file()


def test_required_screenshot_failure_is_explicit_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("privacy_qc.phase3.scanner.cv2.imwrite", lambda *args, **kwargs: False)

    result = _scan(FakeVideoPipeline(), tmp_path, screenshots=True)

    assert result.status is Phase3Status.QC_INCOMPLETE
    assert all(
        frame.faces[0].failure is not None
        and frame.faces[0].failure.stage is Phase3FailureStage.SCREENSHOT
        for frame in result.frames
    )


def test_report_output_failure_is_explicit(tmp_path: Path) -> None:
    result = _scan(FakeVideoPipeline(), tmp_path)
    not_a_directory = tmp_path / "occupied"
    not_a_directory.write_text("file", encoding="utf-8")

    with pytest.raises(Phase3ReportError, match="report output failed"):
        write_phase3_report(result, not_a_directory)


def test_full_frame_scan_is_local_only_and_avoids_safety_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_network(*args, **kwargs):
        raise AssertionError("Phase 3 attempted network access")

    monkeypatch.setattr(socket, "socket", unexpected_network)
    result = _scan(FakeVideoPipeline(), tmp_path)
    rendered = json.dumps(result.as_dict()).upper()

    assert result.status is Phase3Status.PHASE3_SCAN_COMPLETE
    for prohibited in ("PASS", "VIDEO SAFE", "IDENTITY CONFIRMED", "NO LEAK"):
        assert prohibited not in rendered


def test_golden_clear_frame_100_is_retained_with_real_models(tmp_path: Path) -> None:
    gallery_pipeline = OpenCVFacePipeline(
        MODELS / "face_detection_yunet_2023mar.onnx",
        MODELS / "face_recognition_sface_2021dec.onnx",
        score_threshold=0.9,
        nms_threshold=0.3,
        top_k=5000,
    )
    gallery = build_reference_gallery(
        ROOT / "fixtures" / "phase2" / "reference_gallery",
        gallery_pipeline,
        minimum_face_size=80,
        minimum_laplacian_variance=50.0,
    )
    scan_pipeline = OpenCVFacePipeline(
        MODELS / "face_detection_yunet_2023mar.onnx",
        MODELS / "face_recognition_sface_2021dec.onnx",
        score_threshold=0.5,
        nms_threshold=0.3,
        top_k=5000,
    )

    result = scan_full_frame_identity(
        GOLDEN_VIDEO,
        scan_pipeline,
        gallery.profile,
        detector_score_threshold=0.5,
        candidate_threshold=0.3,
        comparison_top_k=3,
        screenshots_enabled=True,
        screenshot_directory=tmp_path / "screenshots",
    )

    assert result.status is Phase3Status.PHASE3_SCAN_COMPLETE
    assert result.frame_manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    assert result.frame_manifest.decoded_frames == 201
    assert result.frame_manifest.analysed_frames == 201
    assert result.processed_frames == 201
    assert [frame.frame.frame_index for frame in result.frames] == list(range(201))
    clear = result.frames[100]
    assert clear.face_count is not None and clear.face_count >= 1
    target_candidates = [
        face for face in clear.faces if face.retained_as_candidate and face.identity is not None
    ]
    assert target_candidates
    assert all(np.isfinite(face.identity.max_similarity) for face in target_candidates)
    screenshot = tmp_path / str(target_candidates[0].screenshot_path)
    assert screenshot.is_file()
