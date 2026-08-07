from __future__ import annotations

import math
from pathlib import Path

import pytest

from privacy_qc.identity import build_reference_gallery
from privacy_qc.models import OpenCVFacePipeline
from privacy_qc.phase3 import Phase3Status, scan_full_frame_identity
from privacy_qc.reporting import write_phase4_report
from privacy_qc.temporal import Phase4Status, analyze_temporal_evidence
from privacy_qc.video import ScanStatus

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / ".local" / "models"
REFERENCES = ROOT / "fixtures" / "phase2" / "reference_gallery"
GOLDENS = (
    (ROOT / "fixtures" / "phase3" / "clear_frame_100.nut", 100, 100, 1),
    (ROOT / "fixtures" / "phase4" / "clear_frames_2.nut", 100, 101, 2),
    (ROOT / "fixtures" / "phase4" / "clear_frames_3.nut", 99, 101, 3),
    (ROOT / "fixtures" / "phase4" / "clear_frames_5.nut", 98, 102, 5),
)


@pytest.fixture(scope="module")
def real_identity_runtime():
    gallery_pipeline = OpenCVFacePipeline(
        MODELS / "face_detection_yunet_2023mar.onnx",
        MODELS / "face_recognition_sface_2021dec.onnx",
        score_threshold=0.9,
        nms_threshold=0.3,
        top_k=5000,
    )
    gallery = build_reference_gallery(
        REFERENCES,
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
    return gallery.profile, scan_pipeline


def _scan(video: Path, output: Path, runtime):
    profile, pipeline = runtime
    phase3 = scan_full_frame_identity(
        video,
        pipeline,
        profile,
        detector_score_threshold=0.5,
        candidate_threshold=0.3,
        comparison_top_k=3,
        screenshots_enabled=True,
        screenshot_directory=output / "screenshots",
    )
    phase4 = analyze_temporal_evidence(
        phase3,
        window_radius_frames=5,
        max_short_event_frames=5,
        identity_spike_delta=0.15,
    )
    return phase3, phase4


@pytest.mark.parametrize(
    ("video", "expected_start", "expected_end", "duration"),
    GOLDENS,
    ids=("one-frame", "two-frame", "three-frame", "five-frame"),
)
def test_real_model_short_leak_golden_gate(
    video: Path,
    expected_start: int,
    expected_end: int,
    duration: int,
    real_identity_runtime,
    tmp_path: Path,
) -> None:
    phase3, phase4 = _scan(video, tmp_path, real_identity_runtime)

    assert phase3.frame_manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    assert phase3.status is Phase3Status.PHASE3_SCAN_COMPLETE
    assert phase3.frame_manifest.decoded_frames == phase3.processed_frames == 201
    assert phase4.status is Phase4Status.PHASE4_TEMPORAL_COMPLETE
    assert len(phase4.events) == 1
    event = phase4.events[0]
    assert event.shot_id == 0
    assert event.start.frame_index == expected_start
    assert event.peak.frame_index == expected_start
    assert event.end.frame_index == expected_end
    assert len(event.members) == duration
    assert event.signals.face_appearance_duration == duration
    assert math.isfinite(event.signals.face_detection_spike)
    assert math.isfinite(event.signals.short_event_score)
    assert event.peak.best_identity_score is not None
    assert math.isfinite(event.peak.best_identity_score)
    assert event.start.observation.frame.presentation_time is not None
    assert event.peak.observation.frame.presentation_time is not None
    assert event.end.observation.frame.presentation_time is not None
    assert all(member.shot_id == event.shot_id for member in event.members)

    artifacts = write_phase4_report(phase4, tmp_path)
    assert artifacts.json_path.is_file()
    contact_sheet = tmp_path / event.contact_sheet_path
    assert contact_sheet.is_file()
    assert event.contact_sheet_frame_indices == tuple(range(expected_start - 5, expected_start + 6))

    if duration == 1:
        clear = phase3.frames[100]
        target_candidates = [
            face for face in clear.faces if face.retained_as_candidate and face.identity is not None
        ]
        assert target_candidates
        assert (tmp_path / str(target_candidates[0].screenshot_path)).is_file()


def test_real_model_hard_cut_does_not_create_surrounded_temporal_glitch(
    real_identity_runtime, tmp_path: Path
) -> None:
    video = ROOT / "fixtures" / "phase4" / "hard_cut_clear_at_100.nut"
    phase3, phase4 = _scan(video, tmp_path, real_identity_runtime)

    assert phase3.frame_manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    assert phase3.status is Phase3Status.PHASE3_SCAN_COMPLETE
    assert phase3.frame_manifest.decoded_frames == 201
    assert phase3.frames[99].frame.shot_id == 0
    assert phase3.frames[100].frame.shot_id == 1
    assert phase3.frames[101].frame.shot_id == 1
    assert any(
        face.retained_as_candidate and face.identity is not None
        for face in phase3.frames[100].faces
    )
    assert phase4.status is Phase4Status.PHASE4_TEMPORAL_COMPLETE
    assert phase4.frames[100].available_before_frames == 0
    assert phase4.events == ()

    artifacts = write_phase4_report(phase4, tmp_path)
    assert artifacts.json_path.is_file()
    assert artifacts.csv_path.is_file()
