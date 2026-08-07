"""Auditable Phase 1 frame-accounting domain models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any


class ScanStatus(str, Enum):
    """Frame-integrity status; neither value is a privacy-safety verdict."""

    FRAME_INTEGRITY_COMPLETE = "FRAME_INTEGRITY_COMPLETE"
    QC_INCOMPLETE = "QC_INCOMPLETE"


class DecodeStatus(str, Enum):
    """Accounting state for a frame actually emitted by the decoder."""

    DECODED_ACCOUNTED = "DECODED_ACCOUNTED"


class AnalysisStatus(str, Enum):
    """Whether an emitted frame completed the whole Phase 1 processing path."""

    PHASE1_COMPLETE = "PHASE1_COMPLETE"
    PHASE1_FAILED = "PHASE1_FAILED"


class FailureStage(str, Enum):
    """Location of scan-level or per-frame failure evidence."""

    OPEN = "OPEN"
    STREAM_SELECTION = "STREAM_SELECTION"
    DEMUX = "DEMUX"
    DECODE = "DECODE"
    TIMING = "TIMING"
    ANALYSIS = "ANALYSIS"


@dataclass(frozen=True)
class ScanFailure:
    """Failure evidence that explains an incomplete manifest."""

    stage: FailureStage
    message: str
    frame_index: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "message": self.message,
            "frame_index": self.frame_index,
        }


@dataclass(frozen=True)
class FrameRecord:
    """Exactly one accounting record for one frame emitted by the decoder."""

    frame_index: int
    pts: int | None
    time_base: Fraction | None
    presentation_time: Fraction | None
    width: int
    height: int
    is_keyframe: bool
    decode_status: DecodeStatus
    analysis_status: AnalysisStatus
    shot_id: int | None
    failure_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "pts": self.pts,
            "time_base": _fraction_dict(self.time_base),
            "presentation_time": _fraction_dict(self.presentation_time),
            "presentation_seconds": (
                float(self.presentation_time) if self.presentation_time is not None else None
            ),
            "width": self.width,
            "height": self.height,
            "is_keyframe": self.is_keyframe,
            "decode_status": self.decode_status.value,
            "analysis_status": self.analysis_status.value,
            "shot_id": self.shot_id,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True)
class FrameManifest:
    """Final fail-closed result of a Phase 1 frame-integrity scan."""

    records: tuple[FrameRecord, ...]
    failures: tuple[ScanFailure, ...]
    status: ScanStatus

    @classmethod
    def finalize(
        cls,
        records: list[FrameRecord],
        failures: list[ScanFailure],
    ) -> FrameManifest:
        immutable_records = tuple(records)
        immutable_failures = tuple(failures)
        decoded_frames = len(immutable_records)
        analysed_frames = sum(
            record.analysis_status is AnalysisStatus.PHASE1_COMPLETE for record in immutable_records
        )
        complete = (
            decoded_frames > 0
            and decoded_frames == analysed_frames
            and not immutable_failures
            and all(record.shot_id is not None for record in immutable_records)
        )
        return cls(
            records=immutable_records,
            failures=immutable_failures,
            status=(ScanStatus.FRAME_INTEGRITY_COMPLETE if complete else ScanStatus.QC_INCOMPLETE),
        )

    @property
    def decoded_frames(self) -> int:
        return len(self.records)

    @property
    def analysed_frames(self) -> int:
        return sum(
            record.analysis_status is AnalysisStatus.PHASE1_COMPLETE for record in self.records
        )

    @property
    def decode_failures(self) -> int:
        decode_stages = {
            FailureStage.OPEN,
            FailureStage.STREAM_SELECTION,
            FailureStage.DEMUX,
            FailureStage.DECODE,
        }
        return sum(failure.stage in decode_stages for failure in self.failures)

    @property
    def analysis_failures(self) -> int:
        return sum(
            failure.stage in {FailureStage.TIMING, FailureStage.ANALYSIS}
            for failure in self.failures
        )

    @property
    def coverage(self) -> float:
        if self.decoded_frames == 0:
            return 0.0
        return self.analysed_frames / self.decoded_frames

    def as_dict(self, *, include_frames: bool = True) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "status": self.status.value,
            "decoded_frames": self.decoded_frames,
            "analysed_frames": self.analysed_frames,
            "decode_failures": self.decode_failures,
            "analysis_failures": self.analysis_failures,
            "coverage": self.coverage,
            "failures": [failure.as_dict() for failure in self.failures],
        }
        if include_frames:
            manifest["frames"] = [record.as_dict() for record in self.records]
        return manifest


def _fraction_dict(value: Fraction | None) -> dict[str, int] | None:
    if value is None:
        return None
    return {"numerator": value.numerator, "denominator": value.denominator}
