"""Command-line entry point for frame integrity and identity evidence."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from privacy_qc import __version__
from privacy_qc.config import ConfigError, load_config
from privacy_qc.identity import (
    GalleryError,
    build_reference_gallery,
    compare_candidate_image,
)
from privacy_qc.identity.gallery import ordered_directory_entries
from privacy_qc.logging import configure_logging
from privacy_qc.models import FaceModelError, OpenCVFacePipeline
from privacy_qc.phase3 import scan_full_frame_identity
from privacy_qc.reporting import (
    Phase3ReportError,
    Phase4ReportError,
    write_phase3_report,
    write_phase4_report,
)
from privacy_qc.temporal import Phase4Status, analyze_temporal_evidence
from privacy_qc.video import ScanStatus, scan_video

QC_INCOMPLETE_EXIT_CODE = 2
COMPARE_SETUP_ERROR_EXIT_CODE = 3


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser without performing any I/O."""
    parser = argparse.ArgumentParser(
        prog="privacy-qc",
        description=(
            "Local-only frame accounting and identity similarity evidence; "
            "this is not a privacy analysis verdict."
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
        help="validated Reference Gallery; activates Phase 3 and Phase 4 evidence processing",
    )
    scan_parser.add_argument(
        "--config",
        default="config.yaml",
        help="strict local YAML configuration (default: config.yaml)",
    )
    scan_parser.add_argument(
        "--output-dir",
        default="privacy_qc_output",
        help="Phase 3/4 reports, screenshots, and event contact-sheet output directory",
    )
    compare_parser = subparsers.add_parser(
        "compare",
        help="compare static images with one validated Reference Gallery",
    )
    compare_parser.add_argument("--references", required=True, help="Reference Gallery directory")
    compare_parser.add_argument("--images", required=True, help="candidate image directory")
    compare_parser.add_argument(
        "--config",
        default="config.yaml",
        help="strict local YAML configuration (default: config.yaml)",
    )
    compare_parser.add_argument(
        "--top-k",
        type=_positive_integer,
        help="override the configured number of ordered top reference matches",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit status."""
    args = build_parser().parse_args(argv)
    configure_logging(verbose=args.verbose)

    if args.command == "scan":
        if args.references:
            return _run_phase4_scan(args)
        manifest = scan_video(args.video)
        print(json.dumps(manifest.as_dict(), indent=2, sort_keys=True))
        if manifest.status is ScanStatus.FRAME_INTEGRITY_COMPLETE:
            return 0
        return QC_INCOMPLETE_EXIT_CODE

    if args.command == "compare":
        return _run_compare(args)

    return QC_INCOMPLETE_EXIT_CODE


def _run_phase4_scan(args: argparse.Namespace) -> int:
    """Run Phase 3 once, then reason over its complete authoritative evidence."""
    try:
        config = load_config(args.config)
        if config.models.face_detector != "yunet" or config.models.face_recognizer != "sface":
            raise ConfigError("Phase 3/4 supports only the reviewed yunet/sface model pair")
        gallery_pipeline = OpenCVFacePipeline(
            config.models.yunet_path,
            config.models.sface_path,
            score_threshold=config.models.detector_score_threshold,
            nms_threshold=config.models.detector_nms_threshold,
            top_k=config.models.detector_top_k,
        )
        gallery = build_reference_gallery(
            args.references,
            gallery_pipeline,
            minimum_face_size=config.identity.minimum_reference_face_size,
            minimum_laplacian_variance=config.identity.minimum_reference_laplacian_variance,
        )
        scan_pipeline = OpenCVFacePipeline(
            config.models.yunet_path,
            config.models.sface_path,
            score_threshold=config.phase3.detector_score_threshold,
            nms_threshold=config.models.detector_nms_threshold,
            top_k=config.models.detector_top_k,
        )
        output_directory = Path(args.output_dir)
        result = scan_full_frame_identity(
            args.video,
            scan_pipeline,
            gallery.profile,
            detector_score_threshold=config.phase3.detector_score_threshold,
            candidate_threshold=config.phase3.candidate_threshold,
            comparison_top_k=config.identity.comparison_top_k,
            screenshots_enabled=config.report.screenshots,
            screenshot_directory=output_directory / "screenshots",
        )
    except GalleryError as exc:
        _print_phase3_error(
            str(exc), gallery_outcomes=[outcome.as_dict() for outcome in exc.outcomes]
        )
        return COMPARE_SETUP_ERROR_EXIT_CODE
    except (ConfigError, FaceModelError, OSError, ValueError) as exc:
        _print_phase3_error(str(exc))
        return COMPARE_SETUP_ERROR_EXIT_CODE

    try:
        phase3_artifacts = write_phase3_report(result, output_directory)
    except Phase3ReportError as exc:
        _print_phase4_error(str(exc), preliminary_phase3_status=result.status.value)
        return QC_INCOMPLETE_EXIT_CODE

    temporal = analyze_temporal_evidence(
        result,
        window_radius_frames=config.phase4.window_radius_frames,
        max_short_event_frames=config.phase4.max_short_event_frames,
        identity_spike_delta=config.phase4.identity_spike_delta,
    )
    if temporal.status is not Phase4Status.PHASE4_TEMPORAL_COMPLETE:
        output = temporal.as_dict(artifacts={"phase3": str(phase3_artifacts.json_path)})
        print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
        return QC_INCOMPLETE_EXIT_CODE
    if temporal.events and not config.report.contact_sheet:
        _print_phase4_error(
            "Phase 4 contact sheets are required for surfaced events but are disabled",
            preliminary_phase3_status=result.status.value,
            preliminary_phase4_status=temporal.status.value,
        )
        return QC_INCOMPLETE_EXIT_CODE
    try:
        phase4_artifacts = write_phase4_report(temporal, output_directory)
    except Phase4ReportError as exc:
        _print_phase4_error(
            str(exc),
            preliminary_phase3_status=result.status.value,
            preliminary_phase4_status=temporal.status.value,
        )
        return QC_INCOMPLETE_EXIT_CODE

    print(
        json.dumps(
            temporal.as_dict(artifacts=phase4_artifacts.as_dict()),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    """Build a profile and emit deterministic static-image similarity evidence."""
    try:
        config = load_config(args.config)
        if config.models.face_detector != "yunet" or config.models.face_recognizer != "sface":
            raise ConfigError("Phase 2 supports only the reviewed yunet/sface model pair")
        pipeline = OpenCVFacePipeline(
            config.models.yunet_path,
            config.models.sface_path,
            score_threshold=config.models.detector_score_threshold,
            nms_threshold=config.models.detector_nms_threshold,
            top_k=config.models.detector_top_k,
        )
        gallery = build_reference_gallery(
            args.references,
            pipeline,
            minimum_face_size=config.identity.minimum_reference_face_size,
            minimum_laplacian_variance=(config.identity.minimum_reference_laplacian_variance),
        )
        candidate_paths = ordered_directory_entries(args.images)
    except GalleryError as exc:
        _print_compare_error(
            str(exc),
            gallery_outcomes=[outcome.as_dict() for outcome in exc.outcomes],
        )
        return COMPARE_SETUP_ERROR_EXIT_CODE
    except (ConfigError, FaceModelError) as exc:
        _print_compare_error(str(exc))
        return COMPARE_SETUP_ERROR_EXIT_CODE

    selected_top_k = args.top_k or config.identity.comparison_top_k
    candidates = [
        compare_candidate_image(
            path,
            pipeline,
            gallery.profile,
            top_k=selected_top_k,
        ).as_dict()
        for path in candidate_paths
    ]
    output = {
        "status": "COMPARISON_COMPLETE",
        "scope": "PHASE2_STATIC_IMAGES_ONLY",
        "gallery": gallery.as_dict(),
        "candidates": candidates,
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


def _print_compare_error(
    message: str,
    *,
    gallery_outcomes: list[dict[str, object]] | None = None,
) -> None:
    output: dict[str, object] = {
        "status": "COMPARISON_SETUP_FAILED",
        "scope": "PHASE2_STATIC_IMAGES_ONLY",
        "error": message,
    }
    if gallery_outcomes:
        output["gallery_outcomes"] = gallery_outcomes
    print(json.dumps(output, indent=2, sort_keys=True))


def _print_phase3_error(
    message: str,
    *,
    gallery_outcomes: list[dict[str, object]] | None = None,
    preliminary_status: str | None = None,
) -> None:
    output: dict[str, object] = {
        "schema_version": 0,
        "scope": "PHASE3_FULL_FRAME_LEAK_SCANNER",
        "status": "QC_INCOMPLETE",
        "error": message,
    }
    if gallery_outcomes:
        output["gallery_outcomes"] = gallery_outcomes
    if preliminary_status is not None:
        output["preliminary_scan_status"] = preliminary_status
    print(json.dumps(output, indent=2, sort_keys=True))


def _print_phase4_error(
    message: str,
    *,
    preliminary_phase3_status: str | None = None,
    preliminary_phase4_status: str | None = None,
) -> None:
    output: dict[str, object] = {
        "schema_version": 0,
        "scope": "PHASE4_TEMPORAL_SINGLE_FRAME_DETECTION",
        "status": "QC_INCOMPLETE",
        "error": message,
    }
    if preliminary_phase3_status is not None:
        output["preliminary_phase3_status"] = preliminary_phase3_status
    if preliminary_phase4_status is not None:
        output["preliminary_phase4_status"] = preliminary_phase4_status
    print(json.dumps(output, indent=2, sort_keys=True))


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
