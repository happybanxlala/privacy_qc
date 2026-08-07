# Phase 4 deterministic Golden fixtures

All Phase 4 videos are deterministic mechanical derivatives of
`fixtures/phase2/synthetic_identity.png`, the project-owned fictional adult portrait.
No external photograph, production video, or dataset is used.

`clear_frames_2.nut`, `clear_frames_3.nut`, and `clear_frames_5.nut` contain 201
authoritative frames at 25 fps. Their respective contiguous source-portrait runs are
frames 100–101, 99–101, and 98–102; all other frames use the same strong mechanical
Gaussian blur as the permanent Phase 3 fixture. These construction descriptions are
fixture provenance, not classifier output or privacy-visibility semantics.

`hard_cut_clear_at_100.nut` contains black frames 0–99, the portrait at frame 100, and
the mechanically blurred portrait at frames 101–200. Phase 1 must assign frame 100 to
a new shot. Phase 4 therefore has no same-shot context before that frame and must not
manufacture a surrounded temporal anomaly using the previous shot.

Regenerate all files locally with the already reviewed PyAV/FFV1/NUT and OpenCV path:

```bash
uv run python scripts/generate_phase4_fixtures.py
```

The generator performs no network access and introduces no new codec, model, source
image, dependency, or licence.
