# Phase 3 — Full-Frame Leak Scanner MVP

## Scope and status semantics

Phase 3 processes every frame emitted by the selected PyAV video decoder against one
validated target `IdentityProfile`. It surfaces identity-similarity candidates for
human review. It is not a complete privacy QC system and produces no automatic privacy
or identity verdict.

`FRAME_INTEGRITY_COMPLETE` remains only the Phase 1 coverage statement.
`PHASE3_SCAN_COMPLETE` means every authoritative frame received one Phase 3 processing
attempt and every detected face received identity evidence. `QC_INCOMPLETE` means
required evidence or output is missing. Zero candidates says only that no observation
met the configured threshold in that run; it does not mean that the target was absent
or the video was safe.

## Authoritative frame path

There is one sequential decode path:

```text
PyAV decoder frame
  -> Phase 1 frame index, PTS, time_base, presentation_time, shot_id
  -> Phase 3 frame observer (exactly once)
  -> YuNet detections (all faces)
  -> SFace alignCrop/feature for each face
  -> existing Phase 2 compare_embedding evidence
```

Phase 3 neither samples frames nor opens the video through OpenCV. A normal zero-face
YuNet result is a completed observation with `face_count = 0`; an inference failure is
explicit failure evidence and makes the scan incomplete.

## Evidence model

Each `FrameObservation` preserves the Phase 1 frame index, exact rational PTS timing,
presentation seconds, shot ID, dimensions, processing status, face count, all face
observations, and failures. Each `FaceObservation` preserves the YuNet bounding box,
five landmarks, confidence, complete Phase 2 `SimilarityEvidence`, candidate metric,
threshold, retention flag, screenshot path, and any failure.

Canonical JSON retains `per_reference`, `max_similarity`, `best_reference`, ordered
`top_k`, `top_k_mean`, and `centroid_similarity` for below-threshold faces as well as
candidates. CSV is one row per detected face and exposes the principal scalar evidence
and provenance. Candidate screenshots use deterministic names such as
`frame_000100_face_00.png` with a visible bounding-box overlay.

## Configuration and calibration

Reference-gallery detection keeps `models.detector_score_threshold`, because gallery
validation may reject uncertain or low-quality inputs. Video scanning separately uses
`phase3.detector_score_threshold`, initially `0.5`. Candidate retention uses the
existing `max_similarity` evidence and the inclusive rule:

```text
retained_as_candidate = max_similarity >= phase3.candidate_threshold
```

The initial candidate threshold is `0.3`. Both values are recall-first MVP calibration
defaults, not validated universal thresholds, proof of identity, safety thresholds, or
production-final constants. `identity.comparison_top_k` controls evidence reporting;
it does not change the candidate metric. Strict configuration rejects unsupported
metrics, non-finite values, and thresholds outside their valid numeric ranges.

## Fail-closed behavior

Video open/stream/decode/timing/accounting errors remain visible in the Phase 1
summary. Frame conversion, YuNet detection, malformed detection, SFace alignment or
embedding, embedding validation/comparison, candidate screenshot, and JSON/CSV output
failures are explicit and cannot become a successful zero-face observation. A failure
for one detected face does not silently remove that face; the overall scan becomes
`QC_INCOMPLETE`.

Normal scan and test execution are local-only and perform no automatic model download
or network request. Models must already exist at explicitly configured paths.

## CLI and report v0

```bash
uv run privacy-qc scan VIDEO \
  --references REFERENCE_GALLERY \
  --config config.yaml \
  --output-dir OUTPUT_DIR
```

The output directory contains `phase3_report.json`, `phase3_faces.csv`, and, when
enabled, `screenshots/`. JSON schema version 0 includes input identity, explicit scan
configuration, Phase 1 frame-integrity summary, Phase 3 processed-frame/failure data,
all frame/face observations, candidate count/list, and artifact paths. Ordering follows
authoritative frame index, YuNet detection order, and deterministic gallery order.

## Golden fixture

`fixtures/phase3/clear_frame_100.nut` contains 201 frames numbered 0–200. It uses the
project-owned fictional Phase 2 identity, strongly blurred except for clear frame 100.
The Golden gate requires all 201 frames to be accounted and processed, and frame 100
to contain finite identity evidence retained as a candidate with a screenshot. It does
not require frame 100 to be the only candidate.

## Explicit boundary and known limitations

Phase 3 implements no temporal analysis or windows, candidate/event aggregation,
tracking or ByteTrack, person detection, Re-ID, Head ROI or rescue, privacy visibility,
blur/mosaic/redaction-quality classification, temporal leak detection, risk scoring,
evidence fusion, automatic privacy verdict, video modification, GUI, cloud service, or
telemetry. Face detection and similarity remain sensitive to image quality, pose,
occlusion, and model limitations. Human review remains authoritative. Implementation
stops at the Phase 3 Exit Point.
