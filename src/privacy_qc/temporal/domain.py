"""Auditable evidence models for Phase 4 temporal anomaly analysis."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any

from privacy_qc.phase3 import FaceObservation, FrameObservation, Phase3ScanResult


class Phase4Status(str, Enum):
    """Processing completion only; neither value is a privacy verdict."""

    PHASE4_TEMPORAL_COMPLETE = "PHASE4_TEMPORAL_COMPLETE"
    QC_INCOMPLETE = "QC_INCOMPLETE"


class Phase4FailureStage(str, Enum):
    UPSTREAM = "UPSTREAM"
    INTEGRITY = "INTEGRITY"
    TEMPORAL = "TEMPORAL"
    CONTACT_SHEET = "CONTACT_SHEET"
    REPORT = "REPORT"


@dataclass(frozen=True)
class Phase4Failure:
    stage: Phase4FailureStage
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"stage": self.stage.value, "message": self.message}


@dataclass(frozen=True)
class TemporalFrameEvidence:
    """A reversible projection of one complete Phase 3 frame observation."""

    observation: FrameObservation
    best_identity_score: float | None
    best_identity_face_index: int | None
    max_detection_confidence: float
    selected_face_area: float | None
    available_before_frames: int
    available_after_frames: int
    window_truncated_before: bool
    window_truncated_after: bool
    identity_spike: float | None
    identity_evidence_appeared: bool

    @property
    def frame_index(self) -> int:
        return self.observation.frame.frame_index

    @property
    def shot_id(self) -> int:
        assert self.observation.frame.shot_id is not None
        return self.observation.frame.shot_id

    @property
    def selected_face(self) -> FaceObservation | None:
        if self.best_identity_face_index is None:
            return None
        return self.observation.faces[self.best_identity_face_index]

    def as_dict(self, *, include_phase3_observation: bool = False) -> dict[str, Any]:
        frame = self.observation.frame
        payload: dict[str, Any] = {
            "frame_index": frame.frame_index,
            "pts": frame.pts,
            "time_base": _fraction_dict(frame.time_base),
            "presentation_time": _fraction_dict(frame.presentation_time),
            "presentation_seconds": float(frame.presentation_time),
            "shot_id": frame.shot_id,
            "best_identity_score": self.best_identity_score,
            "best_identity_face_index": self.best_identity_face_index,
            "max_detection_confidence": self.max_detection_confidence,
            "selected_face_area": self.selected_face_area,
            "available_before_frames": self.available_before_frames,
            "available_after_frames": self.available_after_frames,
            "window_truncated_before": self.window_truncated_before,
            "window_truncated_after": self.window_truncated_after,
            "identity_spike": self.identity_spike,
            "identity_evidence_appeared": self.identity_evidence_appeared,
        }
        if include_phase3_observation:
            payload["phase3_observation"] = self.observation.as_dict()
        return payload


@dataclass(frozen=True)
class TemporalSignals:
    face_detection_spike: float
    identity_spike: float | None
    identity_evidence_appeared: bool
    face_size_change: float | None
    face_appearance_duration: int
    short_event_score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "face_detection_spike": self.face_detection_spike,
            "identity_spike": self.identity_spike,
            "identity_evidence_appeared": self.identity_evidence_appeared,
            "face_size_change": self.face_size_change,
            "face_appearance_duration": self.face_appearance_duration,
            "short_event_score": self.short_event_score,
        }


@dataclass(frozen=True)
class TemporalEvent:
    event_id: str
    shot_id: int
    members: tuple[TemporalFrameEvidence, ...]
    peak: TemporalFrameEvidence
    before_context: tuple[int, ...]
    after_context: tuple[int, ...]
    contact_sheet_frame_indices: tuple[int, ...]
    contact_sheet_path: str
    signals: TemporalSignals

    @property
    def start(self) -> TemporalFrameEvidence:
        return self.members[0]

    @property
    def end(self) -> TemporalFrameEvidence:
        return self.members[-1]

    def as_dict(self) -> dict[str, Any]:
        selected = self.peak.selected_face
        return {
            "event_id": self.event_id,
            "shot_id": self.shot_id,
            "start_frame": self.start.frame_index,
            "peak_frame": self.peak.frame_index,
            "end_frame": self.end.frame_index,
            "duration_frames": len(self.members),
            "start_timing": _timing_dict(self.start.observation),
            "peak_timing": _timing_dict(self.peak.observation),
            "end_timing": _timing_dict(self.end.observation),
            "member_frame_indices": [member.frame_index for member in self.members],
            "supporting_before_context_frames": list(self.before_context),
            "supporting_after_context_frames": list(self.after_context),
            "peak_face_index": self.peak.best_identity_face_index,
            "peak_identity_score": self.peak.best_identity_score,
            "peak_face_provenance": selected.as_dict() if selected is not None else None,
            "temporal_window": self.peak.as_dict(),
            "signals": self.signals.as_dict(),
            "contact_sheet": {
                "path": self.contact_sheet_path,
                "frame_indices": list(self.contact_sheet_frame_indices),
            },
            "member_phase3_observations": [
                member.as_dict(include_phase3_observation=True) for member in self.members
            ],
        }


@dataclass(frozen=True)
class Phase4ScanResult:
    input_path: Path
    phase3_result: Phase3ScanResult
    window_radius_frames: int
    max_short_event_frames: int
    identity_spike_delta: float
    frames: tuple[TemporalFrameEvidence, ...]
    events: tuple[TemporalEvent, ...]
    failures: tuple[Phase4Failure, ...]
    status: Phase4Status

    def with_failure(self, stage: Phase4FailureStage, message: str) -> Phase4ScanResult:
        return replace(
            self,
            failures=(*self.failures, Phase4Failure(stage, message)),
            status=Phase4Status.QC_INCOMPLETE,
        )

    def as_dict(self, *, artifacts: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "schema_version": 0,
            "scope": "PHASE4_TEMPORAL_SINGLE_FRAME_DETECTION",
            "status": self.status.value,
            "completion_semantics": (
                "Processing completion only. Zero surfaced events does not establish target "
                "absence or successful privacy QC."
            ),
            "video": {"path": str(self.input_path)},
            "configuration": {
                "window_radius_frames": self.window_radius_frames,
                "max_short_event_frames": self.max_short_event_frames,
                "identity_spike_delta": self.identity_spike_delta,
                "calibration_note": (
                    "Provisional recall-first temporal evidence calibration; not an identity "
                    "probability, biometric threshold, privacy classification, or verdict."
                ),
            },
            "upstream": {
                "phase1_status": self.phase3_result.frame_manifest.status.value,
                "phase3_status": self.phase3_result.status.value,
                "phase3_configuration": {
                    "detector_score_threshold": self.phase3_result.detector_score_threshold,
                    "candidate_metric": self.phase3_result.candidate_metric,
                    "candidate_threshold": self.phase3_result.candidate_threshold,
                    "comparison_top_k": self.phase3_result.comparison_top_k,
                },
                "phase3_report": "phase3_report.json",
                "phase3_faces_csv": "phase3_faces.csv",
            },
            "processed_frames": len(self.frames),
            "failures": [failure.as_dict() for failure in self.failures],
            "event_count": len(self.events),
            "events": [event.as_dict() for event in self.events],
            "artifacts": artifacts or {},
        }


def _fraction_dict(value: Fraction | None) -> dict[str, int] | None:
    if value is None:
        return None
    return {"numerator": value.numerator, "denominator": value.denominator}


def _timing_dict(observation: FrameObservation) -> dict[str, Any]:
    frame = observation.frame
    return {
        "frame_index": frame.frame_index,
        "pts": frame.pts,
        "time_base": _fraction_dict(frame.time_base),
        "presentation_time": _fraction_dict(frame.presentation_time),
        "presentation_seconds": float(frame.presentation_time),
    }
