"""Sequential PyAV decoder and fail-closed Phase 1 accounting pipeline."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from numbers import Integral
from pathlib import Path

import av
from av.video.frame import VideoFrame

from privacy_qc.video.domain import (
    AnalysisStatus,
    DecodeStatus,
    FailureStage,
    FrameManifest,
    FrameRecord,
    ScanFailure,
)
from privacy_qc.video.shots import HardCutDetector

FrameAnalyser = Callable[[VideoFrame, int], int]
FrameObserver = Callable[[VideoFrame, FrameRecord], None]


def scan_video(
    path: str | Path,
    *,
    frame_analyser: FrameAnalyser | None = None,
    frame_observer: FrameObserver | None = None,
) -> FrameManifest:
    """Decode a local video and account for every frame emitted by the decoder."""
    records: list[FrameRecord] = []
    failures: list[ScanFailure] = []
    detector = HardCutDetector()
    analyse = frame_analyser or detector.analyse
    stream = None

    try:
        container = av.open(str(Path(path)), mode="r")
    except (av.FFmpegError, OSError) as exc:
        failures.append(ScanFailure(FailureStage.OPEN, f"Unable to open input: {exc}"))
        return FrameManifest.finalize(records, failures)

    try:
        stream = _select_video_stream(container, failures)
        if stream is not None:
            try:
                for packet in container.demux(stream):
                    try:
                        decoded = packet.decode()
                    except av.FFmpegError as exc:
                        failures.append(
                            ScanFailure(
                                FailureStage.DECODE,
                                f"Video packet decode failed: {exc}",
                            )
                        )
                        continue

                    for frame in decoded:
                        frame_index = len(records)
                        record, frame_failures = _account_frame(frame, frame_index, analyse)
                        records.append(record)
                        failures.extend(frame_failures)
                        if frame_observer is not None:
                            try:
                                frame_observer(frame, record)
                            except Exception as exc:
                                failures.append(
                                    ScanFailure(
                                        FailureStage.ANALYSIS,
                                        f"Frame observer failed: {exc}",
                                        frame_index,
                                    )
                                )
            except (av.FFmpegError, OSError) as exc:
                failures.append(ScanFailure(FailureStage.DEMUX, f"Video demux failed: {exc}"))
    finally:
        try:
            container.close()
        except (av.FFmpegError, OSError) as exc:
            failures.append(ScanFailure(FailureStage.DEMUX, f"Video container close failed: {exc}"))

    if stream is not None and not records:
        failures.append(
            ScanFailure(FailureStage.DECODE, "Video stream emitted zero usable decoded frames")
        )
    return FrameManifest.finalize(records, failures)


def _select_video_stream(container: av.InputContainer, failures: list[ScanFailure]):
    candidates = [stream for stream in container.streams.video if not _is_attached_picture(stream)]
    if not candidates:
        failures.append(
            ScanFailure(FailureStage.STREAM_SELECTION, "Input has no usable video stream")
        )
        return None
    if len(candidates) != 1:
        failures.append(
            ScanFailure(
                FailureStage.STREAM_SELECTION,
                "Multiple non-attached video streams are unsupported and ambiguous",
            )
        )
        return None
    return candidates[0]


def _is_attached_picture(stream) -> bool:
    disposition = getattr(stream, "disposition", None)
    attached_pic = getattr(disposition, "attached_pic", None)
    return bool(disposition & attached_pic) if attached_pic is not None else False


def _account_frame(
    frame: VideoFrame,
    frame_index: int,
    analyse: FrameAnalyser,
) -> tuple[FrameRecord, list[ScanFailure]]:
    failures: list[ScanFailure] = []
    pts, time_base, presentation_time, timing_error = _presentation_timing(frame)
    shot_id: int | None = None
    analysis_error: str | None = None

    if timing_error is not None:
        failures.append(ScanFailure(FailureStage.TIMING, timing_error, frame_index))
    else:
        try:
            shot_id = analyse(frame, frame_index)
            if not isinstance(shot_id, Integral) or isinstance(shot_id, bool) or shot_id < 0:
                raise ValueError("shot analyser returned an invalid shot_id")
            shot_id = int(shot_id)
        except Exception as exc:
            analysis_error = f"Phase 1 frame analysis failed: {exc}"
            failures.append(ScanFailure(FailureStage.ANALYSIS, analysis_error, frame_index))

    failure_reason = timing_error or analysis_error
    return (
        FrameRecord(
            frame_index=frame_index,
            pts=pts,
            time_base=time_base,
            presentation_time=presentation_time,
            width=int(frame.width),
            height=int(frame.height),
            is_keyframe=bool(frame.key_frame),
            decode_status=DecodeStatus.DECODED_ACCOUNTED,
            analysis_status=(
                AnalysisStatus.PHASE1_COMPLETE
                if failure_reason is None
                else AnalysisStatus.PHASE1_FAILED
            ),
            shot_id=shot_id,
            failure_reason=failure_reason,
        ),
        failures,
    )


def _presentation_timing(
    frame: VideoFrame,
) -> tuple[int | None, Fraction | None, Fraction | None, str | None]:
    raw_pts = frame.pts
    raw_time_base = frame.time_base
    if not isinstance(raw_pts, Integral) or isinstance(raw_pts, bool):
        return None, None, None, "Decoded frame has no usable PTS"
    try:
        time_base = Fraction(raw_time_base) if raw_time_base is not None else None
    except (TypeError, ValueError, ZeroDivisionError):
        time_base = None
    if time_base is None or time_base <= 0:
        return int(raw_pts), None, None, "Decoded frame has no usable time_base"
    pts = int(raw_pts)
    return pts, time_base, pts * time_base, None
