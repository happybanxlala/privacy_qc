from __future__ import annotations

from pathlib import Path

import pytest

from privacy_qc.config import AppConfig, ConfigError, load_config

VALID_CONFIG = """\
scan:
  mode: production
models:
  face_detector: yunet
  face_recognizer: sface
report:
  screenshots: true
  contact_sheet: true
"""


def test_load_valid_configuration(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(VALID_CONFIG, encoding="utf-8")

    config = load_config(path)

    assert isinstance(config, AppConfig)
    assert config.scan.mode == "production"
    assert config.models.face_detector == "yunet"
    assert config.report.contact_sheet is True


def test_malformed_yaml_has_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("scan: [unterminated", encoding="utf-8")

    with pytest.raises(ConfigError, match="Malformed YAML"):
        load_config(path)


def test_missing_configuration_has_defined_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Configuration file not found"):
        load_config(tmp_path / "missing.yaml")


def test_invalid_structure_has_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text("scan:\n  mode: production\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="invalid structure"):
        load_config(path)
