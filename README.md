# Python Privacy QC

Python Privacy QC is a local-first command-line project whose eventual purpose is to
surface evidence for human privacy review. It does not prove that a video has passed
privacy QC.

## Current status: Phase 2 — Face Identity Engine

Phase 2 builds an `IdentityProfile` for one designated person from deliberately chosen
static reference images, then compares static candidate images and emits auditable
cosine-similarity evidence. It uses local YuNet detection and SFace alignment/features.
Every accepted reference retains its own independent embedding; a centroid is derived
without replacing those source features.

This phase does not scan video frames. It contains no multi-face video scanning,
tracking, temporal reasoning, person detection, head rescue, blur/mosaic privacy
classification, leak aggregation, risk scoring, production report, GUI, cloud service,
or telemetry. Similarity is evidence for human review, not identity truth or a privacy
verdict.

The Phase 1 frame-integrity core remains unchanged. It establishes that every frame
emitted by the selected decoder enters the Phase 1 accounting path. A complete run
reports `FRAME_INTEGRITY_COMPLETE`; missing timing, decode/demux error,
frame-processing error, unsupported stream layout, or zero-frame input reports
`QC_INCOMPLETE`. That status guarantees frame-integrity coverage only.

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

Phase 2 pins the smallest sufficient OpenCV flavor,
`opencv-python-headless==4.13.0.92`, plus NumPy 2.3.5. The reviewed macOS x86-64 wheel
has no FFmpeg, x264, or x265 binary and does not conflict with the source-built PyAV
runtime. Exact wheel/model/native-library findings are recorded in
[`docs/licenses.md`](docs/licenses.md).

The macOS bootstrap also performs the explicit model setup. To fetch only the two
reviewed model artifacts:

```bash
scripts/fetch_face_models.sh
uv run python scripts/audit_identity_runtime.py --require-models
```

The fetch script uses fixed HTTPS URLs at immutable OpenCV Zoo tag `4.10.0`, verifies
SHA-256, and writes into ignored `.local/models/`. Normal CLI execution never downloads
a model or contacts the network.

## CLI

Run Phase 1 frame-integrity accounting:

```bash
uv run privacy-qc scan video.mov
```

The command writes a JSON manifest containing summary counters, failure evidence, and
one `FrameRecord` per emitted frame. Exit code `0` means frame integrity is complete;
exit code `2` means `QC_INCOMPLETE`. The legacy `--references` option remains accepted
but is not opened or used in Phase 1.

Build one Reference Gallery and compare a directory of static validation images:

```bash
uv run privacy-qc compare \
  --references fixtures/phase2/reference_gallery/ \
  --images fixtures/phase2/candidates/
```

`compare` reads `config.yaml` by default; use `--config PATH` for another strict local
configuration and `--top-k N` for a calibration-time top-K override. A fatal
configuration, model, directory, or zero-reference profile failure returns exit code
`3`. Candidate-specific decode/no-face/multiple-face/inference failures remain explicit
`UNSCORABLE` records in an otherwise completed comparison.

Successful candidate JSON includes:

- `per_reference`: cosine similarity to every independently stored reference, in
  deterministic gallery order;
- `max_similarity` and `best_reference`: the maximum valid per-reference value and its
  provenance;
- `top_k`: the highest `min(K, reference_count)` values ordered descending, with
  reference names; ties use reference-name ordering;
- `top_k_mean`: arithmetic mean of the retained top-K values;
- `centroid_similarity`: cosine similarity to the L2-normalized mean of individually
  L2-normalized reference embeddings.

No identity decision threshold is hard-coded. Detector confidence, minimum reference
face size, reference Laplacian-variance quality threshold, and top-K are separate
configuration concepts. Laplacian variance is a deterministic sharpness heuristic,
not a universal quality judgment.

Supported static formats are JPEG (`.jpg`, `.jpeg`) and PNG (`.png`). Gallery and
candidate directory entries are sorted deterministically. Unsupported, corrupt,
no-face, and multiple-face inputs are reported rather than silently skipped; the
static-image contract never guesses which face to use.

OpenCV decodes images as three-channel `uint8` BGR arrays. YuNet supplies its bounding
box, confidence, and five landmarks directly to SFace `alignCrop`; the aligned result is
a `112×112×3` BGR image. SFace `feature` returns a `(1, 128)` `float32` embedding. Each
embedding is checked for shape and finite values, flattened, and L2-normalized before
storage or comparison. Cosine similarity is the normalized dot product, matching
`FaceRecognizerSF`'s `FR_COSINE` meaning: larger values indicate closer features. The
code never labels cosine distance, L2 distance, or an identity decision as this value.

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
[`fixtures/phase1/README.md`](fixtures/phase1/README.md) and
[`fixtures/phase2/README.md`](fixtures/phase2/README.md).

```bash
uv run python scripts/generate_phase1_fixtures.py
uv run python scripts/generate_phase2_fixtures.py
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

See [`docs/00_project_charter.md`](docs/00_project_charter.md) for the authoritative
invariants and [`docs/licenses.md`](docs/licenses.md) for the dependency and binary
licensing audit.

## Phase 2 limitations

Phase 2 handles qualified static-image comparison only. Face performance varies with
pose, illumination, occlusion, image quality, and face size. A high similarity does not
establish identity, and a low or unavailable similarity does not establish absence.
Human review remains authoritative. Video face scanning begins only in a later phase;
`FRAME_INTEGRITY_COMPLETE` must never be read as an identity or privacy conclusion.
