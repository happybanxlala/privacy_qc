"""Derive deterministic Phase 2 fixtures from the original synthetic portrait."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures" / "phase2"
SOURCE = FIXTURES / "synthetic_identity.png"


def _write(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise RuntimeError(f"Unable to write fixture: {path}")


def main() -> int:
    source = cv2.imread(str(SOURCE), cv2.IMREAD_COLOR)
    if source is None:
        raise RuntimeError(f"Missing synthetic source fixture: {SOURCE}")
    portrait = cv2.resize(source, (768, 768), interpolation=cv2.INTER_AREA)

    _write(FIXTURES / "reference_gallery" / "front.png", portrait)
    _write(
        FIXTURES / "reference_gallery" / "front_bright.png",
        cv2.convertScaleAbs(portrait, alpha=0.96, beta=12),
    )
    _write(FIXTURES / "candidates" / "same_identity.png", cv2.flip(portrait, 1))
    _write(
        FIXTURES / "candidates" / "no_face.png",
        np.full((768, 768, 3), 180, dtype=np.uint8),
    )

    small = cv2.resize(portrait, (480, 480), interpolation=cv2.INTER_AREA)
    canvas = np.full((520, 1000, 3), 225, dtype=np.uint8)
    canvas[20:500, 10:490] = small
    canvas[20:500, 510:990] = cv2.flip(small, 1)
    _write(FIXTURES / "candidates" / "multiple_faces.png", canvas)
    (FIXTURES / "candidates" / "corrupt.png").write_bytes(b"not a valid PNG")
    (FIXTURES / "candidates" / "unsupported.txt").write_text(
        "This is intentionally not a supported image format.\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
