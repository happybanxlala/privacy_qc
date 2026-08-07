"""Strict, local-only loading for the project YAML configuration."""

from __future__ import annotations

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


@dataclass(frozen=True)
class ReportConfig:
    screenshots: bool
    contact_sheet: bool


@dataclass(frozen=True)
class AppConfig:
    scan: ScanConfig
    models: ModelsConfig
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
    _exact_keys(root, {"scan", "models", "report"}, "configuration root")

    scan = _mapping(root["scan"], "scan")
    models = _mapping(root["models"], "models")
    report = _mapping(root["report"], "report")
    _exact_keys(scan, {"mode"}, "scan")
    _exact_keys(models, {"face_detector", "face_recognizer"}, "models")
    _exact_keys(report, {"screenshots", "contact_sheet"}, "report")

    return AppConfig(
        scan=ScanConfig(mode=_string(scan, "mode", "scan")),
        models=ModelsConfig(
            face_detector=_string(models, "face_detector", "models"),
            face_recognizer=_string(models, "face_recognizer", "models"),
        ),
        report=ReportConfig(
            screenshots=_boolean(report, "screenshots", "report"),
            contact_sheet=_boolean(report, "contact_sheet", "report"),
        ),
    )
