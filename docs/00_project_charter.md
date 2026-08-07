# Python Privacy QC Project Charter

## Purpose

Python Privacy QC exists to surface suspicious evidence that a person designated for
redaction may remain visually identifiable in a video. Human review remains
authoritative. The system is not a proof that a video is safe and must not make such a
claim.

## Invariants

1. Recall is prioritized over precision.
2. Every production QC scan must eventually account for every decodable video frame.
3. Missing analysis coverage must never be interpreted as a clean result.
4. Face recognition is evidence, not truth.
5. A tracking ID is not identity across shots.
6. A single visually identifiable frame is a valid privacy leak.
7. The system surfaces suspicious evidence; human review remains authoritative.
8. Permissive and free licensing is preferred.

## Operating principles

- **Fail closed:** unavailable, incomplete, or unimplemented analysis cannot produce or
  imply `PASS`, `SAFE`, or `VIDEO SAFE`.
- **Local only:** runtime processing stays on the user's machine. The project has no
  telemetry and does not automatically transmit videos, images, references, or other
  user data.
- **No cloud by default:** cloud services and cloud AI APIs are not runtime
  dependencies.
- **Mac first:** macOS is the first development target, while avoidable barriers to
  later portability should not be introduced.
- **CLI first:** the engine and evidence semantics must mature before any GUI work.
- **Evidence, not assurance:** the QC system should surface suspicious evidence, not
  claim that a video is safe.

## Phase 0 boundary

Phase 0 establishes only the project, package, CLI stub, configuration loader, logging,
tests, and licensing documentation. It does not implement video, frame, model,
identity, tracking, privacy-analysis, scoring, or reporting behavior.

## Current Phase 4 boundary

Phase 4 is Temporal Single-Frame Detection MVP v0.2. It consumes the complete ordered
Phase 3 `FrameObservation` sequence, derives explainable same-shot temporal evidence,
aggregates contiguous short anomalies, and produces deterministic event JSON/CSV plus
contact sheets. It preserves exact Phase 1 timing and full Phase 3 face/identity
provenance. Phase 3 candidate retention remains calibration evidence rather than
identity truth. `PHASE4_TEMPORAL_COMPLETE` states processing and artifact completion
only; zero events is not a conclusion about target absence or privacy QC success.

Phase 4 deliberately excludes tracking, person continuity/detection, Re-ID, Head ROI
Rescue, privacy visibility, blur/mosaic/redaction classification, risk scoring,
evidence fusion, automated privacy verdicts, video modification, GUI, cloud services,
and telemetry.
