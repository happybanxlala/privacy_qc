from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av

from privacy_qc.video import (
    AnalysisStatus,
    FailureStage,
    FrameManifest,
    HardCutDetector,
    ScanStatus,
    scan_video,
)
from privacy_qc.video.scanner import _account_frame, _select_video_stream

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "phase1"


def test_cfr_accounts_for_exactly_100_emitted_frames() -> None:
    manifest = scan_video(FIXTURES / "cfr_30fps_100_frames.nut")

    assert manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    assert manifest.decoded_frames == 100
    assert manifest.analysed_frames == 100
    assert manifest.decode_failures == 0
    assert manifest.analysis_failures == 0
    assert manifest.coverage == 1.0
    assert [record.frame_index for record in manifest.records] == list(range(100))
    assert all(record.shot_id is not None for record in manifest.records)


def test_every_cfr_timestamp_is_exactly_pts_times_time_base() -> None:
    manifest = scan_video(FIXTURES / "cfr_30fps_100_frames.nut")

    for record in manifest.records:
        assert record.pts is not None
        assert record.time_base is not None
        assert record.presentation_time == record.pts * record.time_base


def test_vfr_preserves_known_nonuniform_pts_timing() -> None:
    manifest = scan_video(FIXTURES / "vfr_nonuniform.nut")

    assert manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    assert [record.pts for record in manifest.records] == [0, 2560, 6400, 8320, 16000]
    assert [record.time_base for record in manifest.records] == [Fraction(1, 64000)] * 5
    assert [record.presentation_time for record in manifest.records] == [
        Fraction(0),
        Fraction(1, 25),
        Fraction(1, 10),
        Fraction(13, 100),
        Fraction(1, 4),
    ]
    nominal_fps_time = Fraction(2, 30)
    assert manifest.records[2].presentation_time != nominal_fps_time


def test_partial_corruption_is_incomplete_even_with_numeric_full_coverage() -> None:
    manifest = scan_video(FIXTURES / "corrupt_partial.nut")

    assert 0 < manifest.decoded_frames < 100
    assert manifest.analysed_frames == manifest.decoded_frames
    assert manifest.coverage == 1.0
    assert manifest.decode_failures >= 1
    assert any(failure.stage is FailureStage.DECODE for failure in manifest.failures)
    assert manifest.status is ScanStatus.QC_INCOMPLETE
    assert "PASS" not in manifest.status.value
    assert "SAFE" not in manifest.status.value


def test_injected_per_frame_analysis_failure_cannot_disappear() -> None:
    detector = HardCutDetector()

    def fail_on_frame_four(frame: av.VideoFrame, frame_index: int) -> int:
        if frame_index == 4:
            raise RuntimeError("deterministic injected failure")
        return detector.analyse(frame, frame_index)

    manifest = scan_video(
        FIXTURES / "hard_cut.nut",
        frame_analyser=fail_on_frame_four,
    )

    assert manifest.decoded_frames == 6
    assert manifest.analysed_frames == 5
    assert manifest.analysis_failures == 1
    assert manifest.records[4].analysis_status is AnalysisStatus.PHASE1_FAILED
    assert manifest.records[4].shot_id is None
    assert manifest.status is ScanStatus.QC_INCOMPLETE


def test_missing_timing_fails_without_invoking_or_manufacturing_time() -> None:
    frame = av.VideoFrame(16, 16, "gray")
    frame.pts = None
    analyser_called = False

    def analyser(unused_frame: av.VideoFrame, unused_index: int) -> int:
        nonlocal analyser_called
        analyser_called = True
        return 0

    record, failures = _account_frame(frame, 0, analyser)
    manifest = FrameManifest.finalize([record], failures)

    assert analyser_called is False
    assert record.pts is None
    assert record.presentation_time is None
    assert record.analysis_status is AnalysisStatus.PHASE1_FAILED
    assert failures[0].stage is FailureStage.TIMING
    assert manifest.status is ScanStatus.QC_INCOMPLETE


def test_hard_cut_starts_new_shot_and_shot_ids_never_decrease() -> None:
    manifest = scan_video(FIXTURES / "hard_cut.nut")
    shot_ids = [record.shot_id for record in manifest.records]

    assert manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
    assert shot_ids == [0, 0, 0, 1, 1, 1]
    assert shot_ids == sorted(shot_ids)


def test_audio_only_input_is_not_a_successful_zero_frame_scan() -> None:
    manifest = scan_video(FIXTURES / "audio_only.wav")

    assert manifest.decoded_frames == 0
    assert manifest.coverage == 0.0
    assert manifest.decode_failures == 1
    assert manifest.failures[0].stage is FailureStage.STREAM_SELECTION
    assert manifest.status is ScanStatus.QC_INCOMPLETE


def test_multiple_regular_video_streams_are_rejected_as_ambiguous() -> None:
    container = SimpleNamespace(
        streams=SimpleNamespace(
            video=[SimpleNamespace(disposition=0), SimpleNamespace(disposition=0)]
        )
    )
    failures = []

    selected = _select_video_stream(container, failures)

    assert selected is None
    assert failures[0].stage is FailureStage.STREAM_SELECTION
    assert "ambiguous" in failures[0].message


def test_missing_input_returns_structured_incomplete_manifest(tmp_path: Path) -> None:
    manifest = scan_video(tmp_path / "missing.nut")

    assert manifest.status is ScanStatus.QC_INCOMPLETE
    assert manifest.failures[0].stage is FailureStage.OPEN
