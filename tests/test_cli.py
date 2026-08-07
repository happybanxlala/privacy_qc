from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

from privacy_qc.cli import QC_INCOMPLETE_EXIT_CODE, main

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
    assert "privacy" in result.stdout
    assert "analysis" in result.stdout


def test_scan_completes_frame_integrity_without_network_or_reference_access(
    monkeypatch, capsys
) -> None:
    def unexpected_network(*args, **kwargs):
        raise AssertionError("Phase 1 scan attempted network access")

    monkeypatch.setattr(socket, "socket", unexpected_network)
    exit_code = main(
        [
            "scan",
            str(FIXTURES / "hard_cut.nut"),
            "--references",
            "definitely-missing-references/",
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


def test_incomplete_scan_has_nonzero_exit_and_no_safety_claim(capsys) -> None:
    exit_code = main(["scan", str(FIXTURES / "corrupt_partial.nut")])
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert exit_code == QC_INCOMPLETE_EXIT_CODE
    assert output["status"] == "QC_INCOMPLETE"
    assert output["decode_failures"] >= 1
    assert "PASS" not in captured.out.upper()
    assert "SAFE" not in captured.out.upper()
