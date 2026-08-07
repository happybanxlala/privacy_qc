"""Generate tiny deterministic, original Phase 1 video fixtures with PyAV."""

from __future__ import annotations

import shutil
import wave
from fractions import Fraction
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures" / "phase1"
WIDTH = 64
HEIGHT = 48


def _write_ffv1(path: Path, pts_values: list[tuple[int, int]], time_base: Fraction) -> None:
    with av.open(str(path), mode="w", format="nut") as container:
        stream = container.add_stream("ffv1", rate=30)
        stream.width = WIDTH
        stream.height = HEIGHT
        stream.pix_fmt = "gray"
        stream.time_base = time_base
        stream.codec_context.time_base = time_base

        for pts, value in pts_values:
            frame = av.VideoFrame(WIDTH, HEIGHT, "gray")
            frame.planes[0].update(bytes([value]) * frame.planes[0].buffer_size)
            frame.pts = pts
            frame.time_base = time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _make_corrupt(source: Path, destination: Path) -> None:
    shutil.copyfile(source, destination)
    packet_ranges: list[tuple[int, int]] = []
    with av.open(str(source), mode="r") as container:
        stream = container.streams.video[0]
        for packet in container.demux(stream):
            if packet.pos is not None and packet.pos >= 0 and packet.size > 8:
                packet_ranges.append((packet.pos, packet.size))
    if len(packet_ranges) < 8:
        raise RuntimeError("Fixture did not produce enough independently truncatable packets")
    position, size = packet_ranges[7]
    with destination.open("r+b") as fixture:
        fixture.truncate(position + size // 2)


def _write_audio_only(path: Path) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x00" * 80)


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    cfr = FIXTURES / "cfr_30fps_100_frames.nut"
    _write_ffv1(cfr, [(index, 64 + index % 4) for index in range(100)], Fraction(1, 30))
    _write_ffv1(
        FIXTURES / "vfr_nonuniform.nut",
        [(0, 20), (40, 40), (100, 60), (130, 80), (250, 100)],
        Fraction(1, 1000),
    )
    _write_ffv1(
        FIXTURES / "hard_cut.nut",
        [(index, 0 if index < 3 else 255) for index in range(6)],
        Fraction(1, 30),
    )
    _make_corrupt(cfr, FIXTURES / "corrupt_partial.nut")
    _write_audio_only(FIXTURES / "audio_only.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
