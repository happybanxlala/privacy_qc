# Phase 2 static-image fixtures

`synthetic_identity.png` is a project-original, AI-generated portrait created on
2026-08-08 with OpenAI's built-in image generation tool. The prompt requested one
entirely fictional adult who does not resemble any real or famous person, centered in
a plain passport-style studio portrait with no text, logos, watermark, or other people.
It was generated specifically for this repository's face-model integration tests and
is not sourced from a third-party photograph or dataset.

Run the local-only derivation script after installing the reviewed OpenCV runtime:

```bash
uv run python scripts/generate_phase2_fixtures.py
```

The script creates deterministic PNG derivatives:

- `reference_gallery/front.png`: resized source portrait.
- `reference_gallery/front_bright.png`: a mild deterministic brightness variant.
- `candidates/same_identity.png`: horizontally mirrored portrait.
- `candidates/no_face.png`: original solid-color image with no person.
- `candidates/multiple_faces.png`: two copies composed side by side.
- `candidates/corrupt.png`: intentionally invalid PNG bytes.
- `candidates/unsupported.txt`: explicit unsupported-format case.

The derived files are unmodified or mechanically modified project-original material.
No production media, external face photo, or live network access is involved in test
execution.
