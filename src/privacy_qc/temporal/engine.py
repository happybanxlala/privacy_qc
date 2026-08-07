"""Shot-aware temporal evidence reasoning over complete Phase 3 observations."""

from __future__ import annotations

import math
import statistics
from pathlib import Path

from privacy_qc.phase3 import FrameScanStatus, Phase3ScanResult, Phase3Status
from privacy_qc.temporal.domain import (
    Phase4Failure,
    Phase4FailureStage,
    Phase4ScanResult,
    Phase4Status,
    TemporalEvent,
    TemporalFrameEvidence,
    TemporalSignals,
)
from privacy_qc.video import AnalysisStatus, ScanStatus


def analyze_temporal_evidence(
    phase3_result: Phase3ScanResult,
    *,
    window_radius_frames: int,
    max_short_event_frames: int,
    identity_spike_delta: float,
) -> Phase4ScanResult:
    """Produce Phase 4 evidence without performing new face or identity inference."""
    failures: list[Phase4Failure] = []
    try:
        _validate_parameters(window_radius_frames, max_short_event_frames, identity_spike_delta)
        _validate_upstream(phase3_result)
        frames = _project_frames(phase3_result, window_radius_frames)
        events = _aggregate_events(
            frames,
            window_radius_frames=window_radius_frames,
            max_short_event_frames=max_short_event_frames,
            identity_spike_delta=identity_spike_delta,
        )
        _validate_finite_result(frames, events)
        status = Phase4Status.PHASE4_TEMPORAL_COMPLETE
    except Exception as exc:
        frames = ()
        events = ()
        stage = (
            Phase4FailureStage.UPSTREAM
            if phase3_result.status is not Phase3Status.PHASE3_SCAN_COMPLETE
            or phase3_result.frame_manifest.status is not ScanStatus.FRAME_INTEGRITY_COMPLETE
            else Phase4FailureStage.INTEGRITY
        )
        failures.append(Phase4Failure(stage, str(exc)))
        status = Phase4Status.QC_INCOMPLETE
    return Phase4ScanResult(
        input_path=Path(phase3_result.input_path),
        phase3_result=phase3_result,
        window_radius_frames=window_radius_frames,
        max_short_event_frames=max_short_event_frames,
        identity_spike_delta=identity_spike_delta,
        frames=tuple(frames),
        events=tuple(events),
        failures=tuple(failures),
        status=status,
    )


def _validate_parameters(radius: int, maximum: int, delta: float) -> None:
    for name, value in (("window_radius_frames", radius), ("max_short_event_frames", maximum)):
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 120:
            raise ValueError(f"{name} must be an integer between 1 and 120")
    if not isinstance(delta, (int, float)) or isinstance(delta, bool):
        raise ValueError("identity_spike_delta must be numeric")
    if not math.isfinite(float(delta)) or not 0.001 <= float(delta) <= 2.0:
        raise ValueError("identity_spike_delta must be finite and between 0.001 and 2.0")


def _validate_upstream(result: Phase3ScanResult) -> None:
    if result.frame_manifest.status is not ScanStatus.FRAME_INTEGRITY_COMPLETE:
        raise ValueError("Phase 1 frame integrity is incomplete")
    if result.status is not Phase3Status.PHASE3_SCAN_COMPLETE:
        raise ValueError("Phase 3 scan is incomplete")
    if result.failures:
        raise ValueError("Phase 3 contains failure evidence")
    records = result.frame_manifest.records
    observations = result.frames
    if not records or len(records) != len(observations):
        raise ValueError("Phase 3 is missing an authoritative frame observation")
    expected = list(range(len(records)))
    indices = [observation.frame.frame_index for observation in observations]
    if indices != expected:
        raise ValueError("Phase 3 frame observations are duplicate, missing, or out of order")
    if [record.frame_index for record in records] != expected:
        raise ValueError("Phase 1 frame records are duplicate, missing, or out of order")
    previous_shot = -1
    for record, observation in zip(records, observations, strict=True):
        if observation.frame != record:
            raise ValueError(f"Frame {record.frame_index} does not match Phase 1 provenance")
        if (
            record.analysis_status is not AnalysisStatus.PHASE1_COMPLETE
            or record.pts is None
            or record.time_base is None
            or record.presentation_time is None
            or record.shot_id is None
        ):
            raise ValueError(f"Frame {record.frame_index} has incomplete authoritative evidence")
        if record.presentation_time != record.pts * record.time_base:
            raise ValueError(f"Frame {record.frame_index} has inconsistent presentation timing")
        if record.shot_id < previous_shot:
            raise ValueError("shot_id must be non-decreasing in authoritative frame order")
        previous_shot = record.shot_id
        if (
            observation.status is not FrameScanStatus.PHASE3_COMPLETE
            or observation.face_count is None
            or observation.face_count != len(observation.faces)
            or observation.failures
        ):
            raise ValueError(f"Frame {record.frame_index} has incomplete Phase 3 evidence")
        if [face.face_index for face in observation.faces] != list(range(len(observation.faces))):
            raise ValueError(f"Frame {record.frame_index} has malformed face ordering")
        for face in observation.faces:
            if face.failure is not None or face.identity is None:
                raise ValueError(f"Frame {record.frame_index} has incomplete identity evidence")
            detection_values = (
                *face.detection.bounding_box,
                *(coordinate for point in face.detection.landmarks for coordinate in point),
                face.detection.confidence,
            )
            identity_values = (
                face.identity.max_similarity,
                face.identity.top_k_mean,
                face.identity.centroid_similarity,
                *(item.cosine_similarity for item in face.identity.per_reference),
                *(item.cosine_similarity for item in face.identity.top_k),
            )
            if not all(math.isfinite(value) for value in (*detection_values, *identity_values)):
                raise ValueError(f"Frame {record.frame_index} contains non-finite evidence")


def _project_frames(result: Phase3ScanResult, radius: int) -> tuple[TemporalFrameEvidence, ...]:
    preliminary: list[dict[str, object]] = []
    for observation in result.frames:
        valid_faces = [face for face in observation.faces if face.identity is not None]
        selected = min(
            valid_faces,
            key=lambda face: (-face.identity.max_similarity, face.face_index),
            default=None,
        )
        preliminary.append(
            {
                "observation": observation,
                "score": selected.identity.max_similarity if selected is not None else None,
                "face_index": selected.face_index if selected is not None else None,
                "confidence": max(
                    (face.detection.confidence for face in observation.faces), default=0.0
                ),
                "area": (
                    selected.detection.width * selected.detection.height
                    if selected is not None
                    else None
                ),
            }
        )
    projected: list[TemporalFrameEvidence] = []
    for index, item in enumerate(preliminary):
        observation = item["observation"]
        assert hasattr(observation, "frame")
        shot_id = observation.frame.shot_id
        before = [
            other
            for other in preliminary[max(0, index - radius) : index]
            if other["observation"].frame.shot_id == shot_id
        ]
        after = [
            other
            for other in preliminary[index + 1 : index + radius + 1]
            if other["observation"].frame.shot_id == shot_id
        ]
        context_scores = [
            float(other["score"]) for other in (*before, *after) if other["score"] is not None
        ]
        score = item["score"]
        identity_spike = (
            float(score) - statistics.median(context_scores)
            if score is not None and context_scores
            else None
        )
        projected.append(
            TemporalFrameEvidence(
                observation=observation,
                best_identity_score=float(score) if score is not None else None,
                best_identity_face_index=(
                    int(item["face_index"]) if item["face_index"] is not None else None
                ),
                max_detection_confidence=float(item["confidence"]),
                selected_face_area=float(item["area"]) if item["area"] is not None else None,
                available_before_frames=len(before),
                available_after_frames=len(after),
                window_truncated_before=len(before) < radius,
                window_truncated_after=len(after) < radius,
                identity_spike=identity_spike,
                identity_evidence_appeared=score is not None and not context_scores,
            )
        )
    return tuple(projected)


def _aggregate_events(
    frames: tuple[TemporalFrameEvidence, ...],
    *,
    window_radius_frames: int,
    max_short_event_frames: int,
    identity_spike_delta: float,
) -> tuple[TemporalEvent, ...]:
    candidate_indices = {
        index
        for index, frame in enumerate(frames)
        if frame.identity_spike is not None and frame.identity_spike >= identity_spike_delta
    }
    for run in _runs(
        index for index, frame in enumerate(frames) if frame.best_identity_score is not None
    ):
        first, last = run[0], run[-1]
        same_shot = frames[first].shot_id == frames[last].shot_id
        before_absent = (
            first > 0
            and frames[first - 1].shot_id == frames[first].shot_id
            and frames[first - 1].best_identity_score is None
        )
        after_absent = (
            last + 1 < len(frames)
            and frames[last + 1].shot_id == frames[last].shot_id
            and frames[last + 1].best_identity_score is None
        )
        if same_shot and before_absent and after_absent and len(run) <= max_short_event_frames:
            candidate_indices.update(run)

    events: list[TemporalEvent] = []
    for run in _runs(sorted(candidate_indices)):
        members = tuple(frames[index] for index in run)
        if len(run) > max_short_event_frames or any(
            member.shot_id != members[0].shot_id for member in members
        ):
            continue
        before = tuple(
            frame
            for frame in frames[max(0, run[0] - window_radius_frames) : run[0]]
            if frame.shot_id == members[0].shot_id
        )
        after = tuple(
            frame
            for frame in frames[run[-1] + 1 : run[-1] + window_radius_frames + 1]
            if frame.shot_id == members[0].shot_id
        )
        if not before or not after:
            continue
        peak = min(
            members,
            key=lambda frame: (
                -(
                    frame.best_identity_score
                    if frame.best_identity_score is not None
                    else -math.inf
                ),
                frame.frame_index,
            ),
        )
        assert peak.best_identity_score is not None
        if not _both_sides_lower(peak.best_identity_score, before, after, identity_spike_delta):
            continue
        signals = _signals(peak, members, before, after, identity_spike_delta)
        sheet_frames = tuple(
            frame.frame_index
            for frame in frames[
                max(0, peak.frame_index - window_radius_frames) : peak.frame_index
                + window_radius_frames
                + 1
            ]
            if frame.shot_id == peak.shot_id
        )
        event_number = len(events) + 1
        events.append(
            TemporalEvent(
                event_id=f"event_{event_number:04d}",
                shot_id=peak.shot_id,
                members=members,
                peak=peak,
                before_context=tuple(frame.frame_index for frame in before),
                after_context=tuple(frame.frame_index for frame in after),
                contact_sheet_frame_indices=sheet_frames,
                contact_sheet_path=str(
                    Path("events") / f"event_{event_number:04d}" / "contact_sheet.png"
                ),
                signals=signals,
            )
        )
    return tuple(events)


def _both_sides_lower(
    peak_score: float,
    before: tuple[TemporalFrameEvidence, ...],
    after: tuple[TemporalFrameEvidence, ...],
    delta: float,
) -> bool:
    for side in (before, after):
        scores = [
            frame.best_identity_score for frame in side if frame.best_identity_score is not None
        ]
        if scores and peak_score - statistics.median(scores) < delta:
            return False
    return True


def _signals(
    peak: TemporalFrameEvidence,
    members: tuple[TemporalFrameEvidence, ...],
    before: tuple[TemporalFrameEvidence, ...],
    after: tuple[TemporalFrameEvidence, ...],
    delta: float,
) -> TemporalSignals:
    context = (*before, *after)
    context_identity = [
        frame.best_identity_score for frame in context if frame.best_identity_score is not None
    ]
    identity_spike = (
        peak.best_identity_score - statistics.median(context_identity)
        if context_identity and peak.best_identity_score is not None
        else None
    )
    appeared = peak.best_identity_score is not None and not context_identity
    detection_baseline = statistics.median(frame.max_detection_confidence for frame in context)
    detection_spike = (
        max(member.max_detection_confidence for member in members) - detection_baseline
    )
    peak_face = peak.selected_face
    comparable_areas = [
        frame.selected_face_area
        for frame in context
        if frame.observation.face_count == 1
        and frame.selected_face_area is not None
        and peak_face is not None
        and frame.selected_face is not None
        and frame.selected_face.identity is not None
        and peak_face.identity is not None
        and frame.selected_face.identity.best_reference == peak_face.identity.best_reference
    ]
    face_size_change = None
    if (
        peak.observation.face_count == 1
        and peak.selected_face_area is not None
        and comparable_areas
    ):
        baseline_area = statistics.median(comparable_areas)
        if baseline_area > 0:
            face_size_change = (peak.selected_face_area - baseline_area) / baseline_area
    identity_component = 1.0 if appeared else _clamp((identity_spike or 0.0) / (2 * delta))
    detection_component = _clamp(max(0.0, detection_spike))
    size_component = _clamp(abs(face_size_change)) if face_size_change is not None else 0.0
    duration_component = 1.0 / len(members)
    score = (
        0.55 * identity_component
        + 0.20 * detection_component
        + 0.10 * size_component
        + 0.15 * duration_component
    )
    return TemporalSignals(
        face_detection_spike=detection_spike,
        identity_spike=identity_spike,
        identity_evidence_appeared=appeared,
        face_size_change=face_size_change,
        face_appearance_duration=len(members),
        short_event_score=score,
    )


def _runs(indices) -> tuple[tuple[int, ...], ...]:
    groups: list[list[int]] = []
    for index in indices:
        if not groups or index != groups[-1][-1] + 1:
            groups.append([index])
        else:
            groups[-1].append(index)
    return tuple(tuple(group) for group in groups)


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _validate_finite_result(
    frames: tuple[TemporalFrameEvidence, ...], events: tuple[TemporalEvent, ...]
) -> None:
    values: list[float] = []
    for frame in frames:
        values.extend(
            value
            for value in (
                frame.best_identity_score,
                frame.max_detection_confidence,
                frame.selected_face_area,
                frame.identity_spike,
            )
            if value is not None
        )
    for event in events:
        values.extend(
            value
            for value in (
                event.signals.face_detection_spike,
                event.signals.identity_spike,
                event.signals.face_size_change,
                event.signals.short_event_score,
            )
            if value is not None
        )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Temporal processing produced non-finite evidence")
