"""Generate the deterministic Phase 3 clear-single-frame Golden fixture."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "fixtures" / "phase2" / "synthetic_identity.png"
OUTPUT = ROOT / "fixtures" / "phase3" / "clear_frame_100.nut"
FRAME_SIZE = (512, 512)
FRAME_COUNT = 201
CLEAR_FRAME_INDEX = 100
TIME_BASE = Fraction(1, 25)


def main() -> int:
    source = cv2.imread(str(SOURCE), cv2.IMREAD_COLOR)
    if source is None:
        raise RuntimeError(f"Missing project-owned synthetic identity source: {SOURCE}")
    portrait = cv2.resize(source, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(portrait, (151, 151), sigmaX=40.0, sigmaY=40.0)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(OUTPUT), mode="w", format="nut") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height = FRAME_SIZE
        stream.pix_fmt = "bgr0"
        stream.time_base = TIME_BASE
        stream.codec_context.time_base = TIME_BASE
        for frame_index in range(FRAME_COUNT):
            pixels = portrait if frame_index == CLEAR_FRAME_INDEX else blurred
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts = frame_index
            frame.time_base = TIME_BASE
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
