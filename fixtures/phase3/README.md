# Phase 3 Golden clear-frame fixture

`clear_frame_100.nut` is derived entirely from the project-owned fictional portrait at
`fixtures/phase2/synthetic_identity.png`. That portrait's full provenance is recorded
in `fixtures/phase2/README.md`; it is not third-party photography or production media.

Run the local-only deterministic generation command:

```bash
uv run python scripts/generate_phase3_fixtures.py
```

The script resizes the source to 512×512 pixels. Frames 0–99 and 101–200 use the same
strong Gaussian blur (151×151 kernel, sigma 40); frame 100 is the clear resized source.
It writes 201 frames at a 1/25 source time base using lossless FFV1 in a NUT container.
FFV1/NUT come from the project's reviewed, source-built LGPL-only FFmpeg runtime and
require no external encoder library.

The acceptance contract is 201 decoder-emitted frames with contiguous authoritative
indices 0–200. Frame 100 must have finite YuNet/SFace evidence and be retained under
the explicit test calibration. Blurred frames may also be detected or retained; Phase
3 makes no uniqueness, blur-quality, temporal, or privacy-safety assertion.
