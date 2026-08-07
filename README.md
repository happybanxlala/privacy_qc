# Python Privacy QC

Python Privacy QC is a local-first command-line project whose eventual purpose is to
surface video frames with reasonable evidence that a person designated for redaction
may still be visually identifiable. It is an evidence-finding aid for human QC, not a
system that proves a video is safe.

## Current status: Phase 0 — Project Foundation

This repository currently contains packaging, CLI, configuration, logging, testing,
and licensing foundations only. **Phase 0: scanning is intentionally not implemented.**

The project principles are:

- Recall is prioritized over precision.
- Fail closed: missing or unavailable analysis is never a clean result.
- Local only, with no cloud service, telemetry, or automatic upload of user data.
- Mac first, without unnecessary barriers to later portability.
- CLI first; there is no GUI in this phase.
- Human review remains authoritative.

The tool must surface suspicious evidence. It must not claim `PASS`, `SAFE`, or
`VIDEO SAFE` when analysis is incomplete or unavailable.

## Development environment

Python 3.9 or newer is required. On macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
```

The editable install creates the `privacy-qc` console command inside `.venv/bin`.

## CLI

Display help:

```bash
.venv/bin/privacy-qc --help
```

The future scan command is reserved as a fail-closed stub:

```bash
.venv/bin/privacy-qc scan video.mp4 --references references/
```

In Phase 0 it prints `SCAN NOT IMPLEMENTED` to standard error and exits with status
code `2`. It does not open the video or references, contact a network service, create a
report, or imply a successful QC result.

## Configuration

[`config.yaml`](config.yaml) contains the Phase 0 configuration shape. The loader uses
safe YAML parsing and validates the complete structure without downloading or
initializing any models.

## Quality checks

```bash
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

## Project structure

```text
config.yaml                 Default Phase 0 configuration
docs/                       Charter and dependency licensing manifest
fixtures/                   Reserved for future local test fixtures
scripts/                    Reserved for future developer scripts
src/privacy_qc/             Installable Python package and domain namespaces
tests/                      Phase 0 automated tests
```

Directories under `src/privacy_qc/` for video, identity, detection, temporal,
tracking, privacy, scoring, and reporting are namespace placeholders only. They do not
contain Phase 1+ implementations.

