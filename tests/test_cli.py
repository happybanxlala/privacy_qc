from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from privacy_qc.cli import QC_INCOMPLETE_EXIT_CODE, main
from privacy_qc.detection import FaceDetection
from privacy_qc.reporting import Phase4ReportError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "phase1"


def test_installed_console_help() -> None:
    executable = Path(sys.executable).with_name("privacy-qc")

    result = subprocess.run(
        [str(executable), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "usage: privacy-qc" in result.stdout
    assert "scan" in result.stdout
    assert "compare" in result.stdout
    assert "privacy" in result.stdout
    assert "analysis" in result.stdout


def test_scan_completes_frame_integrity_without_network_access(monkeypatch, capsys) -> None:
    def unexpected_network(*args, **kwargs):
        raise AssertionError("Phase 1 scan attempted network access")

    monkeypatch.setattr(socket, "socket", unexpected_network)
    exit_code = main(
        [
            "scan",
            str(FIXTURES / "hard_cut.nut"),
        ]
    )
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert exit_code == 0
    assert captured.err == ""
    assert output["status"] == "FRAME_INTEGRITY_COMPLETE"
    assert output["decoded_frames"] == 6
    assert len(output["frames"]) == 6
    assert "PASS" not in captured.out.upper()
    assert "SAFE" not in captured.out.upper()


DETECTION = FaceDetection(
    bounding_box=(5.0, 5.0, 50.0, 50.0),
    landmarks=((15, 20), (45, 20), (30, 30), (18, 45), (42, 45)),
    confidence=0.99,
)


class CLIFakePipeline:
    def __init__(self, *args, **kwargs) -> None:
        del args, kwargs

    def detect(self, image: np.ndarray) -> tuple[FaceDetection, ...]:
        return () if int(image[0, 0, 0]) == 0 else (DETECTION,)

    def embedding(self, image: np.ndarray, detection: FaceDetection) -> np.ndarray:
        del image, detection
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


def _compare_config(path: Path) -> Path:
    config = path / "config.yaml"
    config.write_text(
        """\
scan:
  mode: production
models:
  face_detector: yunet
  face_recognizer: sface
  yunet_path: missing/yunet.onnx
  sface_path: missing/sface.onnx
  detector_score_threshold: 0.9
  detector_nms_threshold: 0.3
  detector_top_k: 5000
identity:
  minimum_reference_face_size: 1
  minimum_reference_laplacian_variance: 0.0
  comparison_top_k: 2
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
""",
        encoding="utf-8",
    )
    return config


def _write_image(path: Path, value: int) -> None:
    assert cv2.imwrite(str(path), np.full((64, 64, 3), value, dtype=np.uint8))


def test_compare_help(capsys) -> None:
    try:
        main(["compare", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    assert "--references" in capsys.readouterr().out


def test_compare_outputs_auditable_evidence_without_network_or_safety_claim(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    references = tmp_path / "references"
    candidates = tmp_path / "candidates"
    references.mkdir()
    candidates.mkdir()
    _write_image(references / "front.png", 100)
    _write_image(references / "side.png", 120)
    _write_image(candidates / "candidate.png", 100)
    config = _compare_config(tmp_path)
    monkeypatch.setattr("privacy_qc.cli.OpenCVFacePipeline", CLIFakePipeline)

    def unexpected_network(*args, **kwargs):
        raise AssertionError("compare attempted network access")

    monkeypatch.setattr(socket, "socket", unexpected_network)
    exit_code = main(
        [
            "compare",
            "--references",
            str(references),
            "--images",
            str(candidates),
            "--config",
            str(config),
        ]
    )
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert exit_code == 0
    assert output["status"] == "COMPARISON_COMPLETE"
    assert output["gallery"]["reference_embedding_count"] == 2
    assert output["candidates"][0]["metric"] == "cosine_similarity"
    assert len(output["candidates"][0]["per_reference"]) == 2
    assert "max_similarity" in output["candidates"][0]
    assert "centroid_similarity" in output["candidates"][0]
    assert "PASS" not in captured.out.upper()
    assert "SAFE" not in captured.out.upper()


def test_compare_fatal_empty_gallery_has_nonzero_exit(tmp_path: Path, monkeypatch, capsys) -> None:
    references = tmp_path / "references"
    candidates = tmp_path / "candidates"
    references.mkdir()
    candidates.mkdir()
    config = _compare_config(tmp_path)
    monkeypatch.setattr("privacy_qc.cli.OpenCVFacePipeline", CLIFakePipeline)

    exit_code = main(
        [
            "compare",
            "--references",
            str(references),
            "--images",
            str(candidates),
            "--config",
            str(config),
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert exit_code != 0
    assert output["status"] == "COMPARISON_SETUP_FAILED"
    assert "zero usable references" in output["error"]


def test_compare_candidate_no_face_is_explicitly_unscorable(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    references = tmp_path / "references"
    candidates = tmp_path / "candidates"
    references.mkdir()
    candidates.mkdir()
    _write_image(references / "front.png", 100)
    _write_image(candidates / "blank.png", 0)
    config = _compare_config(tmp_path)
    monkeypatch.setattr("privacy_qc.cli.OpenCVFacePipeline", CLIFakePipeline)

    exit_code = main(
        [
            "compare",
            "--references",
            str(references),
            "--images",
            str(candidates),
            "--config",
            str(config),
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["candidates"][0]["status"] == "UNSCORABLE"
    assert output["candidates"][0]["validation"]["reason"] == "NO_FACE"


def test_scan_with_references_runs_phase4_and_preserves_phase3_evidence(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    references = tmp_path / "references"
    references.mkdir()
    _write_image(references / "front.png", 100)
    config = _compare_config(tmp_path)
    output_dir = tmp_path / "output"
    monkeypatch.setattr("privacy_qc.cli.OpenCVFacePipeline", CLIFakePipeline)

    def unexpected_network(*args, **kwargs):
        raise AssertionError("Phase 3/4 scan attempted network access")

    monkeypatch.setattr(socket, "socket", unexpected_network)
    exit_code = main(
        [
            "scan",
            str(FIXTURES / "hard_cut.nut"),
            "--references",
            str(references),
            "--config",
            str(config),
            "--output-dir",
            str(output_dir),
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["status"] == "PHASE4_TEMPORAL_COMPLETE"
    assert output["upstream"]["phase1_status"] == "FRAME_INTEGRITY_COMPLETE"
    assert output["upstream"]["phase3_status"] == "PHASE3_SCAN_COMPLETE"
    assert output["processed_frames"] == 6
    assert output["event_count"] == 0
    assert (output_dir / "phase3_report.json").is_file()
    assert (output_dir / "phase3_faces.csv").is_file()
    assert (output_dir / "phase4_report.json").is_file()
    assert (output_dir / "phase4_events.csv").is_file()
    assert (output_dir / "screenshots" / "frame_000003_face_00.png").is_file()
    phase3 = json.loads((output_dir / "phase3_report.json").read_text(encoding="utf-8"))
    assert phase3["retained_candidate_count"] == 3
    rendered = json.dumps(output).upper()
    assert "PASS" not in rendered
    assert "VIDEO SAFE" not in rendered


def test_phase4_required_output_failure_returns_qc_incomplete(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    references = tmp_path / "references"
    references.mkdir()
    _write_image(references / "front.png", 100)
    config = _compare_config(tmp_path)
    output_dir = tmp_path / "output"
    monkeypatch.setattr("privacy_qc.cli.OpenCVFacePipeline", CLIFakePipeline)
    monkeypatch.setattr(
        "privacy_qc.cli.write_phase4_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            Phase4ReportError("Required contact-sheet generation failed")
        ),
    )

    exit_code = main(
        [
            "scan",
            str(FIXTURES / "hard_cut.nut"),
            "--references",
            str(references),
            "--config",
            str(config),
            "--output-dir",
            str(output_dir),
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert exit_code == QC_INCOMPLETE_EXIT_CODE
    assert output["status"] == "QC_INCOMPLETE"
    assert "contact-sheet" in output["error"]
    assert (output_dir / "phase3_report.json").is_file()


def test_incomplete_scan_has_nonzero_exit_and_no_safety_claim(capsys) -> None:
    exit_code = main(["scan", str(FIXTURES / "corrupt_partial.nut")])
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert exit_code == QC_INCOMPLETE_EXIT_CODE
    assert output["status"] == "QC_INCOMPLETE"
    assert output["decode_failures"] >= 1
    assert "PASS" not in captured.out.upper()
    assert "SAFE" not in captured.out.upper()
