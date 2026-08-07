from __future__ import annotations

import csv
import json
import socket
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import privacy_qc.temporal.engine as temporal_engine
from privacy_qc.detection import FaceDetection
from privacy_qc.identity import SimilarityEvidence
from privacy_qc.identity.comparison import ReferenceSimilarity
from privacy_qc.phase3 import (
    FaceObservation,
    FrameObservation,
    FrameScanStatus,
    Phase3ScanResult,
    Phase3Status,
)
from privacy_qc.reporting import Phase4ReportError, write_phase4_report
from privacy_qc.temporal import Phase4Status, analyze_temporal_evidence
from privacy_qc.video import (
    AnalysisStatus,
    DecodeStatus,
    FrameManifest,
    FrameRecord,
    ScanStatus,
    scan_video,
)

ROOT = Path(__file__).resolve().parents[1]
RENDER_VIDEO = ROOT / "fixtures" / "phase1" / "hard_cut.nut"

DETECTION = FaceDetection(
    bounding_box=(4.0, 5.0, 20.0, 22.0),
    landmarks=((8, 10), (18, 10), (13, 14), (9, 20), (17, 20)),
    confidence=0.9,
)
SECOND_DETECTION = FaceDetection(
    bounding_box=(30.0, 5.0, 18.0, 20.0),
    landmarks=((34, 10), (44, 10), (39, 14), (35, 20), (43, 20)),
    confidence=0.8,
)


def _identity(score: float) -> SimilarityEvidence:
    item = ReferenceSimilarity("target.png", score)
    return SimilarityEvidence((item,), score, "target.png", (item,), score, score)


def _records(count: int, shots: list[int] | None = None) -> tuple[FrameRecord, ...]:
    selected_shots = shots or [0] * count
    return tuple(
        FrameRecord(
            frame_index=index,
            pts=index,
            time_base=Fraction(1, 25),
            presentation_time=Fraction(index, 25),
            width=64,
            height=64,
            is_keyframe=index == 0,
            decode_status=DecodeStatus.DECODED_ACCOUNTED,
            analysis_status=AnalysisStatus.PHASE1_COMPLETE,
            shot_id=selected_shots[index],
        )
        for index in range(count)
    )


def _phase3_result(
    scores: list[float | None],
    *,
    shots: list[int] | None = None,
    records: tuple[FrameRecord, ...] | None = None,
    candidate_threshold: float = 0.8,
    multi_face_frames: set[int] | None = None,
) -> Phase3ScanResult:
    authoritative = records or _records(len(scores), shots)
    manifest = FrameManifest.finalize(list(authoritative), [])
    observations: list[FrameObservation] = []
    for index, (record, score) in enumerate(zip(authoritative, scores, strict=True)):
        faces: list[FaceObservation] = []
        if score is not None:
            faces.append(
                FaceObservation(
                    0,
                    DETECTION,
                    _identity(score),
                    "max_similarity",
                    candidate_threshold,
                    score >= candidate_threshold,
                )
            )
            if multi_face_frames and index in multi_face_frames:
                second_score = score - 0.1
                faces.append(
                    FaceObservation(
                        1,
                        SECOND_DETECTION,
                        _identity(second_score),
                        "max_similarity",
                        candidate_threshold,
                        second_score >= candidate_threshold,
                    )
                )
        observations.append(
            FrameObservation(
                record,
                FrameScanStatus.PHASE3_COMPLETE,
                len(faces),
                tuple(faces),
            )
        )
    return Phase3ScanResult.finalize(
        input_path=RENDER_VIDEO,
        frame_manifest=manifest,
        frames=observations,
        failures=[],
        detector_score_threshold=0.5,
        candidate_metric="max_similarity",
        candidate_threshold=candidate_threshold,
        comparison_top_k=1,
        screenshots_enabled=False,
    )


def _analyze(result: Phase3ScanResult, *, radius: int = 5, maximum: int = 5):
    return analyze_temporal_evidence(
        result,
        window_radius_frames=radius,
        max_short_event_frames=maximum,
        identity_spike_delta=0.15,
    )


def test_default_five_frame_window_is_ordered_and_truncated_at_video_edges() -> None:
    result = _analyze(_phase3_result([0.1] * 11))

    assert result.status is Phase4Status.PHASE4_TEMPORAL_COMPLETE
    assert result.frames[0].available_before_frames == 0
    assert result.frames[0].available_after_frames == 5
    assert result.frames[0].window_truncated_before is True
    assert result.frames[5].available_before_frames == 5
    assert result.frames[5].available_after_frames == 5
    assert result.frames[5].window_truncated_before is False
    assert [frame.frame_index for frame in result.frames] == list(range(11))


def test_configurable_window_and_shot_boundary_never_crosses_context() -> None:
    result = _analyze(
        _phase3_result([0.1] * 8, shots=[0, 0, 0, 0, 1, 1, 1, 1]),
        radius=2,
    )

    assert result.frames[3].available_after_frames == 0
    assert result.frames[4].available_before_frames == 0
    assert result.frames[4].available_after_frames == 2
    assert result.frames[4].window_truncated_before is True


def test_relative_identity_spike_uses_below_candidate_threshold_raw_evidence() -> None:
    scores = [0.1] * 11
    scores[5] = 0.4
    result = _analyze(_phase3_result(scores, candidate_threshold=0.8))

    assert len(result.events) == 1
    event = result.events[0]
    assert (event.start.frame_index, event.peak.frame_index, event.end.frame_index) == (5, 5, 5)
    assert event.peak.selected_face is not None
    assert event.peak.selected_face.retained_as_candidate is False
    assert event.signals.identity_spike == pytest.approx(0.3)
    assert event.signals.identity_evidence_appeared is False


def test_candidate_retention_is_not_identity_truth_or_anomaly_by_itself() -> None:
    result = _analyze(_phase3_result([0.9] * 11, candidate_threshold=0.3))

    assert all(
        face.retained_as_candidate for frame in result.phase3_result.frames for face in frame.faces
    )
    assert result.events == ()


def test_identity_appearance_and_face_detection_spike_are_explicit() -> None:
    result = _analyze(_phase3_result([None] * 5 + [0.7] + [None] * 5))

    event = result.events[0]
    assert event.signals.identity_evidence_appeared is True
    assert event.signals.identity_spike is None
    assert event.signals.face_detection_spike == pytest.approx(0.9)


def test_face_size_change_does_not_guess_correspondence_in_multi_face_peak() -> None:
    scores = [0.1] * 11
    scores[5] = 0.7
    result = _analyze(_phase3_result(scores, multi_face_frames={5}))

    assert result.events[0].signals.face_size_change is None


@pytest.mark.parametrize("duration", [1, 2, 3, 5])
def test_short_contiguous_runs_aggregate_as_one_event(duration: int) -> None:
    start = 6
    scores = [None] * 15
    for index in range(start, start + duration):
        scores[index] = 0.7
    result = _analyze(_phase3_result(scores))

    assert len(result.events) == 1
    event = result.events[0]
    assert event.start.frame_index == start
    assert event.peak.frame_index == start
    assert event.end.frame_index == start + duration - 1
    assert len(event.members) == duration
    assert event.signals.face_appearance_duration == duration
    assert [member.frame_index for member in event.members] == list(range(start, start + duration))


def test_peak_tie_uses_earliest_authoritative_frame() -> None:
    result = _analyze(_phase3_result([None] * 5 + [0.7, 0.7, 0.6] + [None] * 5))

    assert result.events[0].peak.frame_index == 5


def test_run_longer_than_short_maximum_is_not_split_into_fake_events() -> None:
    result = _analyze(_phase3_result([None] * 5 + [0.7] * 6 + [None] * 5))

    assert result.events == ()


def test_shot_edge_high_evidence_does_not_borrow_previous_shot_context() -> None:
    result = _analyze(_phase3_result([None, None, None, 0.8, None, None], shots=[0, 0, 0, 1, 1, 1]))

    assert result.frames[3].available_before_frames == 0
    assert result.frames[3].identity_evidence_appeared is True
    assert result.events == ()


@pytest.mark.parametrize("which", ["phase1", "phase3"])
def test_incomplete_upstream_fails_closed(which: str) -> None:
    result = _phase3_result([None] * 6)
    if which == "phase1":
        result = replace(
            result,
            frame_manifest=replace(result.frame_manifest, status=ScanStatus.QC_INCOMPLETE),
        )
    else:
        result = replace(result, status=Phase3Status.QC_INCOMPLETE)

    temporal = _analyze(result)

    assert temporal.status is Phase4Status.QC_INCOMPLETE
    assert temporal.events == ()


@pytest.mark.parametrize("malformation", ["missing", "duplicate", "out_of_order"])
def test_missing_duplicate_or_out_of_order_observation_fails_closed(malformation: str) -> None:
    result = _phase3_result([None] * 6)
    frames = list(result.frames)
    if malformation == "missing":
        frames.pop()
    elif malformation == "duplicate":
        frames[-1] = frames[-2]
    else:
        frames[1], frames[2] = frames[2], frames[1]

    temporal = _analyze(replace(result, frames=tuple(frames)))

    assert temporal.status is Phase4Status.QC_INCOMPLETE


def test_valid_zero_face_observations_remain_complete_low_evidence() -> None:
    result = _analyze(_phase3_result([None] * 6))

    assert result.status is Phase4Status.PHASE4_TEMPORAL_COMPLETE
    assert result.events == ()
    assert all(frame.max_detection_confidence == 0.0 for frame in result.frames)


def test_inference_failure_is_not_silently_converted_to_zero_face() -> None:
    result = _phase3_result([None] * 6)
    failed = replace(
        result.frames[2],
        status=FrameScanStatus.PHASE3_FAILED,
        face_count=None,
    )
    temporal = _analyze(
        replace(
            result,
            frames=(*result.frames[:2], failed, *result.frames[3:]),
            status=Phase3Status.QC_INCOMPLETE,
        )
    )

    assert temporal.status is Phase4Status.QC_INCOMPLETE


def test_non_finite_identity_evidence_fails_closed() -> None:
    result = _analyze(_phase3_result([0.1, 0.1, float("nan"), 0.1, 0.1]))

    assert result.status is Phase4Status.QC_INCOMPLETE
    assert "non-finite" in result.failures[0].message


@pytest.mark.parametrize("field", ["presentation_time", "shot_id"])
def test_missing_required_timing_or_shot_id_fails_closed(field: str) -> None:
    result = _phase3_result([None] * 6)
    replacement = replace(result.frame_manifest.records[2], **{field: None})
    records = (*result.frame_manifest.records[:2], replacement, *result.frame_manifest.records[3:])
    observation = replace(result.frames[2], frame=replacement)
    frames = (*result.frames[:2], observation, *result.frames[3:])

    temporal = _analyze(
        replace(
            result,
            frame_manifest=replace(result.frame_manifest, records=records),
            frames=frames,
        )
    )

    assert temporal.status is Phase4Status.QC_INCOMPLETE


def test_non_finite_computed_temporal_signal_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = temporal_engine._signals

    def invalid_signal(*args, **kwargs):
        return replace(original(*args, **kwargs), short_event_score=float("nan"))

    monkeypatch.setattr(temporal_engine, "_signals", invalid_signal)
    result = _analyze(_phase3_result([None] * 4 + [0.7] + [None] * 4))

    assert result.status is Phase4Status.QC_INCOMPLETE
    assert "non-finite" in result.failures[0].message


def _renderable_result():
    manifest = scan_video(RENDER_VIDEO)
    assert manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    scores = [0.1, 0.7, 0.1, 0.1, 0.1, 0.1]
    return _analyze(_phase3_result(scores, records=manifest.records), radius=2)


def test_phase4_json_csv_and_contact_sheet_are_deterministic_and_auditable(
    tmp_path: Path,
) -> None:
    result = _renderable_result()
    assert len(result.events) == 1

    artifacts = write_phase4_report(result, tmp_path / "output")
    first_json = artifacts.json_path.read_bytes()
    first_csv = artifacts.csv_path.read_bytes()
    write_phase4_report(result, tmp_path / "output")
    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    with artifacts.csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert artifacts.json_path.read_bytes() == first_json
    assert artifacts.csv_path.read_bytes() == first_csv
    assert len(rows) == payload["event_count"] == 1
    event = payload["events"][0]
    assert event["shot_id"] == 0
    assert event["start_timing"]["pts"] == result.events[0].start.observation.frame.pts
    assert event["member_phase3_observations"][0]["phase3_observation"]["faces"][0]["identity"][
        "max_similarity"
    ] == pytest.approx(0.7)
    assert event["contact_sheet"]["frame_indices"] == [0, 1, 2]
    assert (tmp_path / "output" / event["contact_sheet"]["path"]).is_file()
    rendered = json.dumps(payload).upper()
    for prohibited in ("PASS", "VIDEO SAFE", "IDENTITY CONFIRMED", "NO LEAK"):
        assert prohibited not in rendered


def test_required_contact_sheet_failure_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "privacy_qc.reporting.phase4.cv2.imencode", lambda *args, **kwargs: (False, None)
    )

    with pytest.raises(Phase4ReportError, match="could not encode"):
        write_phase4_report(_renderable_result(), tmp_path / "output")


def test_required_report_output_failure_is_fail_closed(tmp_path: Path) -> None:
    occupied = tmp_path / "occupied"
    occupied.write_text("not a directory", encoding="utf-8")

    with pytest.raises(Phase4ReportError, match="output failed"):
        write_phase4_report(_renderable_result(), occupied)


def test_phase4_analysis_and_reporting_are_local_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_network(*args, **kwargs):
        raise AssertionError("Phase 4 attempted network access")

    monkeypatch.setattr(socket, "socket", unexpected_network)
    result = _renderable_result()
    artifacts = write_phase4_report(result, tmp_path / "output")

    assert artifacts.json_path.is_file()
    assert np.isfinite(result.events[0].signals.short_event_score)
