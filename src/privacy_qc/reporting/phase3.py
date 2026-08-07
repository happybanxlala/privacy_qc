"""Deterministic JSON/CSV evidence artifacts for Phase 3 report v0."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from privacy_qc.phase3 import Phase3ScanResult


class Phase3ReportError(RuntimeError):
    """Raised when required Phase 3 evidence artifacts cannot be completed."""


@dataclass(frozen=True)
class Phase3Artifacts:
    json_path: Path
    csv_path: Path
    screenshots_directory: Path | None

    def as_dict(self) -> dict[str, str]:
        paths = {
            "json": str(self.json_path),
            "csv": str(self.csv_path),
        }
        if self.screenshots_directory is not None:
            paths["screenshots_directory"] = str(self.screenshots_directory)
        return paths


CSV_FIELDS = (
    "frame_index",
    "pts",
    "time_base_numerator",
    "time_base_denominator",
    "presentation_seconds",
    "shot_id",
    "face_index",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "detection_confidence",
    "identity_metric",
    "max_similarity",
    "best_reference",
    "top_k_mean",
    "centroid_similarity",
    "candidate_metric",
    "candidate_threshold",
    "retained_as_candidate",
    "screenshot_path",
    "failure_stage",
    "failure_message",
)


def write_phase3_report(result: Phase3ScanResult, output_directory: str | Path) -> Phase3Artifacts:
    """Write canonical rich JSON and one-row-per-detected-face CSV atomically per file."""
    output = Path(output_directory)
    json_path = output / "phase3_report.json"
    csv_path = output / "phase3_faces.csv"
    screenshots_directory = output / "screenshots" if result.screenshots_enabled else None
    artifacts = Phase3Artifacts(json_path, csv_path, screenshots_directory)
    json_temporary = output / ".phase3_report.json.tmp"
    csv_temporary = output / ".phase3_faces.csv.tmp"
    try:
        output.mkdir(parents=True, exist_ok=True)
        payload = result.as_dict(artifacts=artifacts.as_dict())
        json_temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        with csv_temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(_csv_rows(result))
        os.replace(csv_temporary, csv_path)
        os.replace(json_temporary, json_path)
    except (OSError, TypeError, ValueError, csv.Error) as exc:
        for temporary in (json_temporary, csv_temporary):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        raise Phase3ReportError(f"Required Phase 3 report output failed: {exc}") from exc
    return artifacts


def _csv_rows(result: Phase3ScanResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frame in result.frames:
        for face in frame.faces:
            evidence = face.identity
            time_base = frame.frame.time_base
            failure = face.failure
            rows.append(
                {
                    "frame_index": frame.frame.frame_index,
                    "pts": frame.frame.pts,
                    "time_base_numerator": time_base.numerator if time_base is not None else "",
                    "time_base_denominator": (
                        time_base.denominator if time_base is not None else ""
                    ),
                    "presentation_seconds": (
                        float(frame.frame.presentation_time)
                        if frame.frame.presentation_time is not None
                        else ""
                    ),
                    "shot_id": frame.frame.shot_id if frame.frame.shot_id is not None else "",
                    "face_index": face.face_index,
                    "bbox_x": face.detection.bounding_box[0],
                    "bbox_y": face.detection.bounding_box[1],
                    "bbox_width": face.detection.bounding_box[2],
                    "bbox_height": face.detection.bounding_box[3],
                    "detection_confidence": face.detection.confidence,
                    "identity_metric": "cosine_similarity" if evidence is not None else "",
                    "max_similarity": evidence.max_similarity if evidence is not None else "",
                    "best_reference": evidence.best_reference if evidence is not None else "",
                    "top_k_mean": evidence.top_k_mean if evidence is not None else "",
                    "centroid_similarity": (
                        evidence.centroid_similarity if evidence is not None else ""
                    ),
                    "candidate_metric": face.candidate_metric,
                    "candidate_threshold": face.candidate_threshold,
                    "retained_as_candidate": str(face.retained_as_candidate).lower(),
                    "screenshot_path": face.screenshot_path or "",
                    "failure_stage": failure.stage.value if failure is not None else "",
                    "failure_message": failure.message if failure is not None else "",
                }
            )
    return rows
