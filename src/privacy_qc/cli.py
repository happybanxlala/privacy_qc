"""Command-line entry point for the Phase 0 project foundation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from privacy_qc import __version__
from privacy_qc.logging import configure_logging

SCAN_NOT_IMPLEMENTED = "SCAN NOT IMPLEMENTED"
SCAN_NOT_IMPLEMENTED_EXIT_CODE = 2


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser without performing any I/O."""
    parser = argparse.ArgumentParser(
        prog="privacy-qc",
        description=(
            "Local-first foundation for surfacing possible privacy-redaction misses. "
            "Scanning is not implemented in Phase 0."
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
        help="reserved Phase 0 command; always reports that scanning is unavailable",
    )
    scan_parser.add_argument("video", help="future video input path (not opened in Phase 0)")
    scan_parser.add_argument(
        "--references",
        required=True,
        help="future reference directory (not opened in Phase 0)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit status."""
    args = build_parser().parse_args(argv)
    configure_logging(verbose=args.verbose)

    if args.command == "scan":
        print(
            f"{SCAN_NOT_IMPLEMENTED}: Phase 0 performs no QC analysis.",
            file=sys.stderr,
        )
        return SCAN_NOT_IMPLEMENTED_EXIT_CODE

    return SCAN_NOT_IMPLEMENTED_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
