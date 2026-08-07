"""Generate deterministic Phase 4 short-run and shot-boundary Golden fixtures."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fixtures" / "phase2" / "synthetic_identity.png"
OUTPUT = ROOT / "fixtures" / "phase4"
FRAME_SIZE = (512, 512)
FRAME_COUNT = 201
TIME_BASE = Fraction(1, 25)
RUNS = {
    "clear_frames_2.nut": range(100, 102),
    "clear_frames_3.nut": range(99, 102),
    "clear_frames_5.nut": range(98, 103),
}


def _write_video(path: Path, frames: list[np.ndarray]) -> None:
    with av.open(str(path), mode="w", format="nut") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height = FRAME_SIZE
        stream.pix_fmt = "bgr0"
        stream.time_base = TIME_BASE
        stream.codec_context.time_base = TIME_BASE
        for frame_index, pixels in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts = frame_index
            frame.time_base = TIME_BASE
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main() -> int:
    source = cv2.imread(str(SOURCE), cv2.IMREAD_COLOR)
    if source is None:
        raise RuntimeError(f"Missing project-owned synthetic identity source: {SOURCE}")
    portrait = cv2.resize(source, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(portrait, (151, 151), sigmaX=40.0, sigmaY=40.0)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, clear_indices in RUNS.items():
        clear = set(clear_indices)
        _write_video(
            OUTPUT / filename,
            [portrait if index in clear else blurred for index in range(FRAME_COUNT)],
        )

    black = np.zeros_like(portrait)
    hard_cut_frames = [black for _ in range(100)] + [portrait] + [blurred for _ in range(100)]
    _write_video(OUTPUT / "hard_cut_clear_at_100.nut", hard_cut_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
