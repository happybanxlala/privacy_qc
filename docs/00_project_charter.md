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

## Current Phase 3 boundary

Phase 3 is the Full-Frame Leak Scanner MVP. It joins the authoritative Phase 1
decoder-emitted frame sequence to Phase 2 YuNet/SFace similarity evidence, retains all
detected faces and raw below-threshold evidence, and emits deterministic JSON, CSV,
and optional candidate screenshots. `PHASE3_SCAN_COMPLETE` states evidence-processing
completion only. It is not proof of identity, target absence, redaction quality, or
video safety.

Phase 3 deliberately excludes temporal reasoning, temporal windows, aggregation,
tracking, person detection, Head ROI Rescue, privacy visibility or blur/mosaic
classification, leak-event detection, risk scoring, evidence fusion, automated
privacy verdicts, video modification, GUI, cloud services, and telemetry.
