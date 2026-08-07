"""Evidence-oriented domain models for the Phase 3 full-frame scanner."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any

from privacy_qc.detection import FaceDetection
from privacy_qc.identity import SimilarityEvidence
from privacy_qc.video import FrameManifest, FrameRecord, ScanStatus


class Phase3Status(str, Enum):
    """Completion status; neither value is an identity or privacy verdict."""

    PHASE3_SCAN_COMPLETE = "PHASE3_SCAN_COMPLETE"
    QC_INCOMPLETE = "QC_INCOMPLETE"


class FrameScanStatus(str, Enum):
    PHASE3_COMPLETE = "PHASE3_COMPLETE"
    PHASE3_FAILED = "PHASE3_FAILED"


class Phase3FailureStage(str, Enum):
    PHASE1 = "PHASE1"
    FRAME_CONVERSION = "FRAME_CONVERSION"
    DETECTION = "DETECTION"
    ALIGNMENT = "ALIGNMENT"
    EMBEDDING = "EMBEDDING"
    COMPARISON = "COMPARISON"
    SCREENSHOT = "SCREENSHOT"


@dataclass(frozen=True)
class Phase3Failure:
    stage: Phase3FailureStage
    message: str
    frame_index: int
    face_index: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "message": self.message,
            "frame_index": self.frame_index,
            "face_index": self.face_index,
        }


@dataclass(frozen=True)
class FaceObservation:
    """One detected face, including evidence below the retention threshold."""

    face_index: int
    detection: FaceDetection
    identity: SimilarityEvidence | None
    candidate_metric: str
    candidate_threshold: float
    retained_as_candidate: bool
    screenshot_path: str | None = None
    failure: Phase3Failure | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "face_index": self.face_index,
            **self.detection.as_dict(),
            "identity": self.identity.as_dict() if self.identity is not None else None,
            "candidate_metric": self.candidate_metric,
            "candidate_threshold": self.candidate_threshold,
            "retained_as_candidate": self.retained_as_candidate,
            "screenshot_path": self.screenshot_path,
            "failure": self.failure.as_dict() if self.failure is not None else None,
        }


@dataclass(frozen=True)
class FrameObservation:
    """Exactly one Phase 3 processing attempt for one Phase 1 FrameRecord."""

    frame: FrameRecord
    status: FrameScanStatus
    face_count: int | None
    faces: tuple[FaceObservation, ...]
    failures: tuple[Phase3Failure, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame.frame_index,
            "pts": self.frame.pts,
            "time_base": _fraction_dict(self.frame.time_base),
            "presentation_time": _fraction_dict(self.frame.presentation_time),
            "presentation_seconds": (
                float(self.frame.presentation_time)
                if self.frame.presentation_time is not None
                else None
            ),
            "shot_id": self.frame.shot_id,
            "width": self.frame.width,
            "height": self.frame.height,
            "status": self.status.value,
            "phase3_processing_attempted": True,
            "face_count": self.face_count,
            "faces": [face.as_dict() for face in self.faces],
            "failures": [failure.as_dict() for failure in self.failures],
        }


@dataclass(frozen=True)
class Phase3ScanResult:
    input_path: Path
    frame_manifest: FrameManifest
    frames: tuple[FrameObservation, ...]
    failures: tuple[Phase3Failure, ...]
    detector_score_threshold: float
    candidate_metric: str
    candidate_threshold: float
    comparison_top_k: int
    screenshots_enabled: bool
    status: Phase3Status

    @classmethod
    def finalize(
        cls,
        *,
        input_path: str | Path,
        frame_manifest: FrameManifest,
        frames: list[FrameObservation],
        failures: list[Phase3Failure],
        detector_score_threshold: float,
        candidate_metric: str,
        candidate_threshold: float,
        comparison_top_k: int,
        screenshots_enabled: bool,
    ) -> Phase3ScanResult:
        immutable_frames = tuple(frames)
        immutable_failures = tuple(failures)
        complete = (
            frame_manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE
            and len(immutable_frames) == frame_manifest.decoded_frames
            and [item.frame.frame_index for item in immutable_frames]
            == list(range(frame_manifest.decoded_frames))
            and all(item.status is FrameScanStatus.PHASE3_COMPLETE for item in immutable_frames)
            and not immutable_failures
        )
        return cls(
            input_path=Path(input_path),
            frame_manifest=frame_manifest,
            frames=immutable_frames,
            failures=immutable_failures,
            detector_score_threshold=detector_score_threshold,
            candidate_metric=candidate_metric,
            candidate_threshold=candidate_threshold,
            comparison_top_k=comparison_top_k,
            screenshots_enabled=screenshots_enabled,
            status=(Phase3Status.PHASE3_SCAN_COMPLETE if complete else Phase3Status.QC_INCOMPLETE),
        )

    @property
    def processed_frames(self) -> int:
        return len(self.frames)

    @property
    def completed_frames(self) -> int:
        return sum(frame.status is FrameScanStatus.PHASE3_COMPLETE for frame in self.frames)

    @property
    def coverage(self) -> float:
        if self.frame_manifest.decoded_frames == 0:
            return 0.0
        return self.completed_frames / self.frame_manifest.decoded_frames

    @property
    def retained_candidates(self) -> tuple[tuple[FrameObservation, FaceObservation], ...]:
        return tuple(
            (frame, face)
            for frame in self.frames
            for face in frame.faces
            if face.retained_as_candidate
        )

    def as_dict(self, *, artifacts: dict[str, str] | None = None) -> dict[str, Any]:
        try:
            size_bytes = self.input_path.stat().st_size
        except OSError:
            size_bytes = None
        retained = [
            {
                "frame_index": frame.frame.frame_index,
                "presentation_seconds": (
                    float(frame.frame.presentation_time)
                    if frame.frame.presentation_time is not None
                    else None
                ),
                "face_index": face.face_index,
                "max_similarity": (
                    face.identity.max_similarity if face.identity is not None else None
                ),
                "best_reference": (
                    face.identity.best_reference if face.identity is not None else None
                ),
                "screenshot_path": face.screenshot_path,
            }
            for frame, face in self.retained_candidates
        ]
        return {
            "schema_version": 0,
            "scope": "PHASE3_FULL_FRAME_LEAK_SCANNER",
            "status": self.status.value,
            "video": {"path": str(self.input_path), "size_bytes": size_bytes},
            "configuration": {
                "detector_score_threshold": self.detector_score_threshold,
                "candidate_metric": self.candidate_metric,
                "candidate_threshold": self.candidate_threshold,
                "comparison_top_k": self.comparison_top_k,
                "screenshots": self.screenshots_enabled,
            },
            "frame_integrity": self.frame_manifest.as_dict(include_frames=False),
            "phase3_processed_frames": self.processed_frames,
            "phase3_completed_frames": self.completed_frames,
            "phase3_coverage": self.coverage,
            "phase3_failures": [failure.as_dict() for failure in self.failures],
            "frames": [frame.as_dict() for frame in self.frames],
            "retained_candidate_count": len(retained),
            "retained_candidates": retained,
            "artifacts": artifacts or {},
        }


def _fraction_dict(value: Fraction | None) -> dict[str, int] | None:
    if value is None:
        return None
    return {"numerator": value.numerator, "denominator": value.denominator}
