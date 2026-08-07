from __future__ import annotations

import builtins
import socket
import subprocess
import sys
from pathlib import Path

from privacy_qc.cli import SCAN_NOT_IMPLEMENTED_EXIT_CODE, main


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


def test_scan_is_fail_closed_without_file_or_network_access(monkeypatch, capsys) -> None:
    def unexpected_access(*args, **kwargs):
        raise AssertionError("Phase 0 scan attempted external access")

    monkeypatch.setattr(builtins, "open", unexpected_access)
    monkeypatch.setattr(socket, "socket", unexpected_access)

    exit_code = main(
        ["scan", "definitely-missing-video.mp4", "--references", "missing-references/"]
    )
    captured = capsys.readouterr()

    assert exit_code == SCAN_NOT_IMPLEMENTED_EXIT_CODE
    assert captured.out == ""
    assert captured.err.startswith("SCAN NOT IMPLEMENTED")
    assert "PASS" not in captured.err.upper()
    assert "SAFE" not in captured.err.upper()
