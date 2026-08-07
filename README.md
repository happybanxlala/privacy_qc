# Python Privacy QC

Python Privacy QC is a local-first command-line project whose eventual purpose is to
surface evidence for human privacy review. It does not prove that a video has passed
privacy QC.

## Current status: Phase 1 — Frame Integrity Core

Phase 1 establishes that every frame actually emitted by the selected decoder enters
the Phase 1 accounting path. A complete run reports `FRAME_INTEGRITY_COMPLETE`; any
missing timing, decode/demux error, frame-processing error, unsupported stream layout,
or zero-frame input reports `QC_INCOMPLETE`.

This status guarantees frame-integrity coverage only. Phase 1 contains no face
detection, recognition, identity matching, tracking, privacy classification, temporal
leak detection, risk scoring, GUI, cloud service, or telemetry.

The project principles remain:

- Recall is prioritized over precision.
- Missing coverage fails closed and cannot become a clean result.
- Runtime processing is local only.
- Mac first and CLI first.
- Human review remains authoritative.

## Development environment

Development uses `uv` and Python 3.13. PyAV 18 requires Python 3.11 or newer, so the
package metadata no longer claims Python 3.9 compatibility.

The stock PyAV wheel is deliberately rejected because it bundles GPL codec libraries
including x264 and x265. On macOS, bootstrap the reviewed source-built runtime:

```bash
scripts/bootstrap_macos.sh
```

The script downloads the official FFmpeg 8.1.2 source, verifies SHA-256
`464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c`,
builds shared LGPLv2.1-or-later libraries with GPL, nonfree, external autodetection,
and network protocols disabled, then builds PyAV 18.0.0 from its source distribution
against those libraries. `uv.toml` prohibits binary PyAV packages.

PyAV's build interface requires an absolute `--ffmpeg-dir` and does not expose a
portable environment variable. The bootstrap therefore creates an uv environment and
the project marks it unmanaged so later `uv run` commands cannot silently rebuild or
replace the audited native artifact. Rerun the bootstrap after moving the checkout.

Audit the installed native runtime at any time:

```bash
uv run python scripts/audit_video_runtime.py
```

## CLI

Run Phase 1 frame-integrity accounting:

```bash
uv run privacy-qc scan video.mov
```

The command writes a JSON manifest containing summary counters, failure evidence, and
one `FrameRecord` per emitted frame. Exit code `0` means frame integrity is complete;
exit code `2` means `QC_INCOMPLETE`. The legacy `--references` option remains accepted
but is not opened or used in Phase 1.

## Frame and coverage semantics

- `frame_index` is the contiguous decoder-emission ordinal `0..N-1`, never a time.
- `pts` and rational `time_base` are preserved from each decoded frame.
- authoritative `presentation_time` is the exact rational product `pts × time_base`;
  there is no `frame_index / fps` fallback.
- CFR and VFR frames are decoded as presented without resampling, duplication, or
  dropping.
- `coverage = analysed_frames / decoded_frames` for non-empty inputs, where Phase 1
  “analysed” means timing validation, hard-cut processing, and record finalization.
- numeric coverage alone never decides status. Any failure or zero decoded frames is
  `QC_INCOMPLETE`.
- `shot_id` begins at zero, is non-decreasing, and increments on an obvious hard cut;
  the cut frame starts the new shot.

Stream selection supports exactly one non-attached-picture video stream. Inputs with no
usable video stream or multiple regular video streams fail closed rather than being
guessed. Metadata frame counts, duration, and nominal frame rate are never proof of
decoded coverage.

## Deterministic fixtures and validation

Fixture sources and regeneration details are in
[`fixtures/phase1/README.md`](fixtures/phase1/README.md).

```bash
uv run python scripts/generate_phase1_fixtures.py
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

See [`docs/00_project_charter.md`](docs/00_project_charter.md) for the authoritative
invariants and [`docs/licenses.md`](docs/licenses.md) for the dependency and binary
licensing audit.
