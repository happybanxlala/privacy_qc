"""Deterministic Phase 4 contact-sheet, JSON, and event CSV artifacts."""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from privacy_qc.temporal import Phase4ScanResult, Phase4Status, TemporalEvent
from privacy_qc.video.scanner import _is_attached_picture


class Phase4ReportError(RuntimeError):
    """Raised when required Phase 4 evidence artifacts cannot be completed."""


@dataclass(frozen=True)
class Phase4Artifacts:
    json_path: Path
    csv_path: Path
    events_directory: Path

    def as_dict(self) -> dict[str, str]:
        return {
            "json": str(self.json_path),
            "csv": str(self.csv_path),
            "events_directory": str(self.events_directory),
        }


CSV_FIELDS = (
    "event_id",
    "shot_id",
    "start_frame",
    "peak_frame",
    "end_frame",
    "duration_frames",
    "start_time",
    "peak_time",
    "end_time",
    "peak_face_index",
    "peak_identity_score",
    "face_detection_spike",
    "identity_spike",
    "identity_evidence_appeared",
    "face_size_change",
    "face_appearance_duration",
    "short_event_score",
    "contact_sheet_path",
)


def write_phase4_report(result: Phase4ScanResult, output_directory: str | Path) -> Phase4Artifacts:
    """Render required sheets, then write canonical JSON and one-row-per-event CSV."""
    if result.status is not Phase4Status.PHASE4_TEMPORAL_COMPLETE:
        raise Phase4ReportError("Cannot write successful Phase 4 artifacts for incomplete evidence")
    output = Path(output_directory)
    artifacts = Phase4Artifacts(
        output / "phase4_report.json",
        output / "phase4_events.csv",
        output / "events",
    )
    json_temporary = output / ".phase4_report.json.tmp"
    csv_temporary = output / ".phase4_events.csv.tmp"
    try:
        output.mkdir(parents=True, exist_ok=True)
        _render_contact_sheets(result, output)
        payload = result.as_dict(artifacts=artifacts.as_dict())
        json_temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        with csv_temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(_csv_rows(result))
        os.replace(csv_temporary, artifacts.csv_path)
        os.replace(json_temporary, artifacts.json_path)
    except Exception as exc:
        for temporary in (json_temporary, csv_temporary):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(exc, Phase4ReportError):
            raise
        raise Phase4ReportError(f"Required Phase 4 evidence output failed: {exc}") from exc
    return artifacts


def _render_contact_sheets(result: Phase4ScanResult, output: Path) -> None:
    if not result.events:
        return
    required = {
        frame_index for event in result.events for frame_index in event.contact_sheet_frame_indices
    }
    images: dict[int, np.ndarray] = {}
    records = result.phase3_result.frame_manifest.records
    decoded_count = 0
    try:
        with av.open(str(result.input_path), mode="r") as container:
            streams = [
                stream for stream in container.streams.video if not _is_attached_picture(stream)
            ]
            if len(streams) != 1:
                raise Phase4ReportError("Evidence rendering found an ambiguous video stream")
            for frame in container.decode(streams[0]):
                if decoded_count >= len(records):
                    raise Phase4ReportError("Evidence rendering decoded an unexpected extra frame")
                record = records[decoded_count]
                _validate_rendered_frame(frame, record, decoded_count)
                if decoded_count in required:
                    images[decoded_count] = frame.to_ndarray(format="bgr24")
                decoded_count += 1
    except (av.FFmpegError, OSError) as exc:
        raise Phase4ReportError(f"Required contact-sheet decode failed: {exc}") from exc
    if decoded_count != len(records):
        raise Phase4ReportError(
            f"Evidence rendering frame mismatch: decoded {decoded_count}, expected {len(records)}"
        )
    missing = sorted(required - set(images))
    if missing:
        raise Phase4ReportError(f"Contact-sheet pixels missing for frames: {missing}")
    for event in result.events:
        destination = output / event.contact_sheet_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        sheet = _compose_contact_sheet(
            event,
            images,
            {frame.frame_index: frame for frame in result.frames},
        )
        temporary = destination.with_name(".contact_sheet.png.tmp")
        encoded, buffer = cv2.imencode(".png", sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not encoded:
            raise Phase4ReportError(f"OpenCV could not encode {destination}")
        try:
            temporary.write_bytes(buffer.tobytes())
            os.replace(temporary, destination)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise Phase4ReportError(f"Contact-sheet write failed: {destination}: {exc}") from exc


def _validate_rendered_frame(frame: av.VideoFrame, record, frame_index: int) -> None:
    try:
        time_base = Fraction(frame.time_base) if frame.time_base is not None else None
    except (TypeError, ValueError, ZeroDivisionError):
        time_base = None
    pts = frame.pts
    if (
        frame_index != record.frame_index
        or pts != record.pts
        or time_base != record.time_base
        or pts is None
        or time_base is None
        or pts * time_base != record.presentation_time
        or frame.width != record.width
        or frame.height != record.height
    ):
        raise Phase4ReportError(
            f"Evidence rendering frame mismatch at authoritative frame {frame_index}"
        )


def _compose_contact_sheet(
    event: TemporalEvent,
    images: dict[int, np.ndarray],
    projections: dict[int, Any],
) -> np.ndarray:
    tile_width = 256
    tile_height = 292
    image_height = 256
    columns = min(4, len(event.contact_sheet_frame_indices))
    rows = math.ceil(len(event.contact_sheet_frame_indices) / columns)
    sheet = np.full((rows * tile_height, columns * tile_width, 3), 24, dtype=np.uint8)
    member_indices = {member.frame_index for member in event.members}
    for position, frame_index in enumerate(event.contact_sheet_frame_indices):
        image = images[frame_index]
        scale = min(tile_width / image.shape[1], image_height / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        tile = np.full((tile_height, tile_width, 3), 24, dtype=np.uint8)
        x = (tile_width - resized.shape[1]) // 2
        y = (image_height - resized.shape[0]) // 2
        tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        marker = " PEAK" if frame_index == event.peak.frame_index else ""
        marker += " EVENT" if frame_index in member_indices else ""
        observation = projections[frame_index]
        seconds = float(observation.observation.frame.presentation_time)
        cv2.putText(
            tile,
            f"frame {frame_index}{marker}",
            (8, 273),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            f"t={seconds:.6f}s",
            (8, 289),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )
        if frame_index in member_indices:
            colour = (0, 80, 255) if frame_index == event.peak.frame_index else (0, 220, 220)
            cv2.rectangle(tile, (1, 1), (tile_width - 2, tile_height - 2), colour, 3)
        row, column = divmod(position, columns)
        sheet[
            row * tile_height : (row + 1) * tile_height,
            column * tile_width : (column + 1) * tile_width,
        ] = tile
    return sheet


def _csv_rows(result: Phase4ScanResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in result.events:
        signals = event.signals
        rows.append(
            {
                "event_id": event.event_id,
                "shot_id": event.shot_id,
                "start_frame": event.start.frame_index,
                "peak_frame": event.peak.frame_index,
                "end_frame": event.end.frame_index,
                "duration_frames": len(event.members),
                "start_time": float(event.start.observation.frame.presentation_time),
                "peak_time": float(event.peak.observation.frame.presentation_time),
                "end_time": float(event.end.observation.frame.presentation_time),
                "peak_face_index": event.peak.best_identity_face_index,
                "peak_identity_score": event.peak.best_identity_score,
                "face_detection_spike": signals.face_detection_spike,
                "identity_spike": signals.identity_spike
                if signals.identity_spike is not None
                else "",
                "identity_evidence_appeared": str(signals.identity_evidence_appeared).lower(),
                "face_size_change": (
                    signals.face_size_change if signals.face_size_change is not None else ""
                ),
                "face_appearance_duration": signals.face_appearance_duration,
                "short_event_score": signals.short_event_score,
                "contact_sheet_path": event.contact_sheet_path,
            }
        )
    return rows
