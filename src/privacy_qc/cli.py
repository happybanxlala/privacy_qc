"""Command-line entry point for Phase 1 frame-integrity scanning."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from privacy_qc import __version__
from privacy_qc.logging import configure_logging
from privacy_qc.video import ScanStatus, scan_video

QC_INCOMPLETE_EXIT_CODE = 2


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser without performing any I/O."""
    parser = argparse.ArgumentParser(
        prog="privacy-qc",
        description=(
            "Local-only Phase 1 frame-integrity accounting. This does not perform privacy analysis."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="enable debug-level application logging",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    scan_parser = subparsers.add_parser(
        "scan",
        help="decode and account for every emitted video frame",
    )
    scan_parser.add_argument("video", help="local video input path")
    scan_parser.add_argument(
        "--references",
        help="reserved for a future phase; accepted but not opened or used",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit status."""
    args = build_parser().parse_args(argv)
    configure_logging(verbose=args.verbose)

    if args.command == "scan":
        manifest = scan_video(args.video)
        print(json.dumps(manifest.as_dict(), indent=2, sort_keys=True))
        if manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE:
            return 0
        return QC_INCOMPLETE_EXIT_CODE

    return QC_INCOMPLETE_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
