# Phase 4 — Temporal Single-Frame Detection MVP v0.2

## Scope and evidence boundary

Phase 4 surfaces short temporal anomalies for human review. Its authoritative input is
one complete ordered `Phase3ScanResult`, including every `FrameObservation` and every
face's raw `SimilarityEvidence` whether or not Phase 3 retained it as a candidate.
Phase 4 never runs YuNet or SFace and never interprets `retained_as_candidate` as
identity truth.

The reversible per-frame projection records exact `frame_index`, PTS, rational
`time_base`, rational `presentation_time`, `shot_id`, strongest identity evidence and
its `face_index`, maximum detection confidence, and selected face area. “Strongest”
means strongest evidence in that frame only. Canonical Phase 3 observations remain in
the event provenance; the projection is not an irreversible replacement.

## Temporal window and hard cuts

The default window radius is five authoritative frames (`t-5 … t … t+5`) and is
strictly configurable from 1 to 120. A window includes only the centre frame's
`shot_id`. At a video or shot edge it is truncated and reports available before/after
counts plus explicit truncation flags. Previous-shot frames never become context for a
new-shot frame.

The primary short anomaly requires lower or absent evidence on both sides in the same
shot. A high-evidence first frame after a hard cut remains auditable Phase 3 evidence,
but lacks bilateral same-shot context and is not labelled as a surrounded Phase 4
anomaly.

## Temporal signals and calibration

- `face_detection_spike` is the event detection-confidence increase over the median
  valid same-shot context. A completed zero-face observation contributes zero
  detection evidence. Detector failure makes the upstream result incomplete instead.
- `identity_spike` is the peak `max_similarity` difference from surrounding valid
  identity evidence. Missing valid similarity remains `null`; no numeric sentinel is
  invented. `identity_evidence_appeared` explicitly records evidence appearing while
  surrounding valid identity evidence is absent.
- `face_size_change` is supporting evidence only. It is available only for a
  single-face peak and single-face context selected by the same strongest-evidence rule
  with matching best-reference provenance. This is not tracking or person continuity;
  ambiguous multi-face cases remain `null`.
- `face_appearance_duration` is the contiguous event length in authoritative frame
  units. Event start, peak, and end retain exact presentation timing.
- `short_event_score` deterministically combines only the preceding Phase 4 temporal
  components. It is an anomaly-ranking aid, not risk, privacy, identity probability,
  or a production verdict. All component values remain in the report.

The v0 `identity_spike_delta` is `0.15`. It is a provisional recall-first temporal
contrast calibration. The reviewed fixtures show no valid surrounding identity
evidence and approximately `0.9698573351` peak max-similarity evidence for the
project-owned portrait. The delta additionally keeps below-Phase-3-threshold relative
spikes eligible in focused tests. It is fixture/calibration derived, not a universal
biometric threshold or identity rule. Phase 3 detector `0.5` and candidate-retention
`0.3` values are unchanged.

## Event aggregation and peak selection

Contiguous anomalous members within one shot become one event. The maximum is strictly
configurable and defaults to five frames, covering 1-, 2-, 3-, and 5-frame fixtures.
A longer run is rejected as a Phase 4 short event; it is never chopped into fake short
events. Events cannot cross `shot_id` and are ordered by authoritative frame order.
Peak selection uses strongest member identity evidence, with earliest frame index as
the deterministic tie-break.

Each event preserves start/peak/end frames and timing, member indices, before/after
support indices, peak face and full evidence provenance, all temporal signals, score,
and contact-sheet metadata.

## Artifacts and rendering

The reference-enabled CLI preserves all Phase 3 artifacts and adds:

```text
phase4_report.json
phase4_events.csv
events/event_0001/contact_sheet.png
```

JSON is the canonical rich artifact and uses `allow_nan=False`. CSV has one row per
aggregated event. Contact sheets show ordered same-shot context around the peak and
mark event members/peak without blur, mosaic, redaction, or visibility labels.

Contact-sheet pixels are obtained by a rendering-only second local decode after event
selection. It performs no inference and cannot change event existence. Every decoded
frame is checked against Phase 1 frame index, PTS, time base, presentation time, and
dimensions. A mismatch or missing image fails closed.

## Completion and fail-closed semantics

`PHASE4_TEMPORAL_COMPLETE` means complete Phase 1 and Phase 3 evidence, valid temporal
processing, and required Phase 4 output completed. `QC_INCOMPLETE` covers incomplete
upstream status, missing/duplicate/out-of-order frames, missing timing or shot IDs,
malformed/non-finite evidence, temporal exceptions, rendering mismatch, contact-sheet
failure, and JSON/CSV failure. A normal completed zero-face frame is valid low evidence;
an inference failure is not.

Zero surfaced events means only that this Phase 4 calibration surfaced none. It does
not establish target absence or successful privacy QC. Human review remains
authoritative.

## Golden fixtures and Exit Point

The permanent Phase 3 `clear_frame_100.nut` fixture supplies the 1-frame Gate.
Phase 4 adds deterministic 2-, 3-, and 5-frame contiguous runs plus a hard-cut case.
All are mechanically derived from the fictional project-owned portrait and generated
by `scripts/generate_phase4_fixtures.py`. Real reviewed YuNet/SFace integration tests
require exactly one correctly aggregated short event for each short-run fixture. The
hard-cut test requires Phase 3 identity evidence at the cut while Phase 4 emits no
surrounded anomaly from previous-shot context.

This reaches the Phase 4 Exit Point only. Wide shots, small/severe-pose faces, detector
misses, face-evidence continuity gaps, person continuity/tracking, person detection,
Re-ID, Head ROI Rescue, blur/mosaic/privacy-visibility meaning, risk scoring, evidence
fusion, and production privacy verdicts remain explicitly outside Phase 4.
