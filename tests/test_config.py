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
  yunet_path: models/yunet.onnx
  sface_path: models/sface.onnx
  detector_score_threshold: 0.9
  detector_nms_threshold: 0.3
  detector_top_k: 5000
identity:
  minimum_reference_face_size: 80
  minimum_reference_laplacian_variance: 50.0
  comparison_top_k: 3
phase3:
  detector_score_threshold: 0.5
  candidate_metric: max_similarity
  candidate_threshold: 0.3
phase4:
  window_radius_frames: 5
  max_short_event_frames: 5
  identity_spike_delta: 0.15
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
    assert config.models.yunet_path == tmp_path / "models/yunet.onnx"
    assert config.identity.comparison_top_k == 3
    assert config.phase3.detector_score_threshold == 0.5
    assert config.phase3.candidate_metric == "max_similarity"
    assert config.phase3.candidate_threshold == 0.3
    assert config.phase4.window_radius_frames == 5
    assert config.phase4.max_short_event_frames == 5
    assert config.phase4.identity_spike_delta == 0.15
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


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("detector_score_threshold: 0.9", "detector_score_threshold: 1.1", "between"),
        ("detector_top_k: 5000", "detector_top_k: 0", "integer"),
        ("comparison_top_k: 3", "comparison_top_k: 0", "integer"),
        ("detector_score_threshold: 0.5", "detector_score_threshold: 1.1", "between"),
        ("candidate_threshold: 0.3", "candidate_threshold: -1.1", "between"),
        ("candidate_metric: max_similarity", "candidate_metric: centroid", "max_similarity"),
        ("window_radius_frames: 5", "window_radius_frames: 0", "between"),
        ("max_short_event_frames: 5", "max_short_event_frames: true", "integer"),
        ("identity_spike_delta: 0.15", "identity_spike_delta: 2.1", "between"),
        (
            "minimum_reference_laplacian_variance: 50.0",
            "minimum_reference_laplacian_variance: -1",
            ">= 0.0",
        ),
    ],
)
def test_invalid_phase2_values_fail_explicitly(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(VALID_CONFIG.replace(old, new), encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_non_finite_threshold_fails_explicitly(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(
        VALID_CONFIG.replace("candidate_threshold: 0.3", "candidate_threshold: .nan"),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="finite"):
        load_config(path)


@pytest.mark.parametrize("value", [".nan", ".inf", "false", "0.0"])
def test_invalid_phase4_delta_fails_explicitly(tmp_path: Path, value: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(
        VALID_CONFIG.replace("identity_spike_delta: 0.15", f"identity_spike_delta: {value}"),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_config(path)
