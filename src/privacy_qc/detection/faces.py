"""Face-detection evidence without video-scanning semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FaceDetection:
    """One YuNet detection and the five landmarks required by SFace."""

    bounding_box: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...]
    confidence: float

    def __post_init__(self) -> None:
        if len(self.landmarks) != 5:
            raise ValueError("FaceDetection requires exactly five landmarks")

    @property
    def width(self) -> float:
        return self.bounding_box[2]

    @property
    def height(self) -> float:
        return self.bounding_box[3]

    def as_yunet_row(self) -> tuple[float, ...]:
        """Return OpenCV's x/y/w/h, landmark pairs, confidence layout."""
        flattened = tuple(coordinate for point in self.landmarks for coordinate in point)
        return (*self.bounding_box, *flattened, self.confidence)

    def as_dict(self) -> dict[str, Any]:
        return {
            "bounding_box": {
                "x": self.bounding_box[0],
                "y": self.bounding_box[1],
                "width": self.bounding_box[2],
                "height": self.bounding_box[3],
            },
            "confidence": self.confidence,
            "landmarks": [{"x": point[0], "y": point[1]} for point in self.landmarks],
        }
