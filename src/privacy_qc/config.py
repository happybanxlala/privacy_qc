"""Strict, local-only loading for the project YAML configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration cannot be loaded or validated."""


@dataclass(frozen=True)
class ScanConfig:
    mode: str


@dataclass(frozen=True)
class ModelsConfig:
    face_detector: str
    face_recognizer: str
    yunet_path: Path
    sface_path: Path
    detector_score_threshold: float
    detector_nms_threshold: float
    detector_top_k: int


@dataclass(frozen=True)
class IdentityConfig:
    minimum_reference_face_size: int
    minimum_reference_laplacian_variance: float
    comparison_top_k: int


@dataclass(frozen=True)
class Phase3Config:
    detector_score_threshold: float
    candidate_metric: str
    candidate_threshold: float


@dataclass(frozen=True)
class Phase4Config:
    window_radius_frames: int
    max_short_event_frames: int
    identity_spike_delta: float


@dataclass(frozen=True)
class ReportConfig:
    screenshots: bool
    contact_sheet: bool


@dataclass(frozen=True)
class AppConfig:
    scan: ScanConfig
    models: ModelsConfig
    identity: IdentityConfig
    phase3: Phase3Config
    phase4: Phase4Config
    report: ReportConfig


def _mapping(value: object, location: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{location} keys must be strings")
    return value


def _exact_keys(mapping: Mapping[str, Any], expected: set[str], location: str) -> None:
    actual = set(mapping)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    details = []
    if missing:
        details.append(f"missing keys: {', '.join(missing)}")
    if extra:
        details.append(f"unknown keys: {', '.join(extra)}")
    if details:
        raise ConfigError(f"{location} has invalid structure ({'; '.join(details)})")


def _string(mapping: Mapping[str, Any], key: str, location: str) -> str:
    value = mapping[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location}.{key} must be a non-empty string")
    return value


def _boolean(mapping: Mapping[str, Any], key: str, location: str) -> bool:
    value = mapping[key]
    if not isinstance(value, bool):
        raise ConfigError(f"{location}.{key} must be a boolean")
    return value


def _integer(
    mapping: Mapping[str, Any],
    key: str,
    location: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    value = mapping[key]
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        range_text = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        raise ConfigError(f"{location}.{key} must be an integer {range_text}")
    return value


def _number(
    mapping: Mapping[str, Any],
    key: str,
    location: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    value = mapping[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{location}.{key} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{location}.{key} must be finite")
    if number < minimum or (maximum is not None and number > maximum):
        range_text = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        raise ConfigError(f"{location}.{key} must be {range_text}")
    return number


def _path(mapping: Mapping[str, Any], key: str, location: str, base: Path) -> Path:
    raw = _string(mapping, key, location)
    path = Path(raw).expanduser()
    return path if path.is_absolute() else base / path


def load_config(path: str | Path) -> AppConfig:
    """Load and validate configuration without network or model side effects."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration file not found: {config_path}") from exc
    except OSError as exc:
        raise ConfigError(f"Unable to read configuration file: {config_path}: {exc}") from exc

    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in configuration file {config_path}: {exc}") from exc

    root = _mapping(loaded, "configuration root")
    _exact_keys(
        root,
        {"scan", "models", "identity", "phase3", "phase4", "report"},
        "configuration root",
    )

    scan = _mapping(root["scan"], "scan")
    models = _mapping(root["models"], "models")
    identity = _mapping(root["identity"], "identity")
    phase3 = _mapping(root["phase3"], "phase3")
    phase4 = _mapping(root["phase4"], "phase4")
    report = _mapping(root["report"], "report")
    _exact_keys(scan, {"mode"}, "scan")
    _exact_keys(
        models,
        {
            "face_detector",
            "face_recognizer",
            "yunet_path",
            "sface_path",
            "detector_score_threshold",
            "detector_nms_threshold",
            "detector_top_k",
        },
        "models",
    )
    _exact_keys(
        identity,
        {
            "minimum_reference_face_size",
            "minimum_reference_laplacian_variance",
            "comparison_top_k",
        },
        "identity",
    )
    _exact_keys(
        phase3,
        {"detector_score_threshold", "candidate_metric", "candidate_threshold"},
        "phase3",
    )
    _exact_keys(
        phase4,
        {"window_radius_frames", "max_short_event_frames", "identity_spike_delta"},
        "phase4",
    )
    _exact_keys(report, {"screenshots", "contact_sheet"}, "report")

    return AppConfig(
        scan=ScanConfig(mode=_string(scan, "mode", "scan")),
        models=ModelsConfig(
            face_detector=_string(models, "face_detector", "models"),
            face_recognizer=_string(models, "face_recognizer", "models"),
            yunet_path=_path(models, "yunet_path", "models", config_path.parent),
            sface_path=_path(models, "sface_path", "models", config_path.parent),
            detector_score_threshold=_number(
                models, "detector_score_threshold", "models", minimum=0.0, maximum=1.0
            ),
            detector_nms_threshold=_number(
                models, "detector_nms_threshold", "models", minimum=0.0, maximum=1.0
            ),
            detector_top_k=_integer(models, "detector_top_k", "models", minimum=1),
        ),
        identity=IdentityConfig(
            minimum_reference_face_size=_integer(
                identity, "minimum_reference_face_size", "identity", minimum=1
            ),
            minimum_reference_laplacian_variance=_number(
                identity,
                "minimum_reference_laplacian_variance",
                "identity",
                minimum=0.0,
            ),
            comparison_top_k=_integer(identity, "comparison_top_k", "identity", minimum=1),
        ),
        phase3=Phase3Config(
            detector_score_threshold=_number(
                phase3,
                "detector_score_threshold",
                "phase3",
                minimum=0.0,
                maximum=1.0,
            ),
            candidate_metric=_candidate_metric(phase3),
            candidate_threshold=_number(
                phase3,
                "candidate_threshold",
                "phase3",
                minimum=-1.0,
                maximum=1.0,
            ),
        ),
        phase4=Phase4Config(
            window_radius_frames=_integer(
                phase4,
                "window_radius_frames",
                "phase4",
                minimum=1,
                maximum=120,
            ),
            max_short_event_frames=_integer(
                phase4,
                "max_short_event_frames",
                "phase4",
                minimum=1,
                maximum=120,
            ),
            identity_spike_delta=_number(
                phase4,
                "identity_spike_delta",
                "phase4",
                minimum=0.001,
                maximum=2.0,
            ),
        ),
        report=ReportConfig(
            screenshots=_boolean(report, "screenshots", "report"),
            contact_sheet=_boolean(report, "contact_sheet", "report"),
        ),
    )


def _candidate_metric(mapping: Mapping[str, Any]) -> str:
    metric = _string(mapping, "candidate_metric", "phase3")
    if metric != "max_similarity":
        raise ConfigError("phase3.candidate_metric must be max_similarity")
    return metric
