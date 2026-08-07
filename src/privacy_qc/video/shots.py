"""Small, explainable hard-cut detector for Phase 1 shot IDs."""

from __future__ import annotations

from dataclasses import dataclass, field

from av.video.frame import VideoFrame


@dataclass
class HardCutDetector:
    """Assign shot IDs using mean absolute difference of tiny grayscale frames."""

    threshold: float = 0.45
    sample_width: int = 32
    sample_height: int = 32
    _previous: bytes | None = field(default=None, init=False, repr=False)
    _shot_id: int = field(default=0, init=False, repr=False)

    def analyse(self, frame: VideoFrame, frame_index: int) -> int:
        """Return a non-decreasing shot ID; the cut frame starts the new shot."""
        del frame_index
        sample = _grayscale_sample(frame, self.sample_width, self.sample_height)
        if self._previous is not None:
            difference = sum(
                abs(current - previous)
                for current, previous in zip(sample, self._previous, strict=True)
            ) / (len(sample) * 255)
            if difference >= self.threshold:
                self._shot_id += 1
        self._previous = sample
        return self._shot_id


def _grayscale_sample(frame: VideoFrame, width: int, height: int) -> bytes:
    grayscale = frame.reformat(format="gray")
    plane = grayscale.planes[0]
    pixels = memoryview(plane)
    line_size = plane.line_size
    sample = bytearray(width * height)
    for target_y in range(height):
        source_y = target_y * grayscale.height // height
        for target_x in range(width):
            source_x = target_x * grayscale.width // width
            sample[target_y * width + target_x] = pixels[source_y * line_size + source_x]
    return bytes(sample)
