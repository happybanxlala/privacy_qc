"""Identity profile state that retains every independent reference feature."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from privacy_qc.detection import FaceDetection

EmbeddingArray = NDArray[np.float32]


class ProfileError(ValueError):
    """Raised when invalid features cannot form a usable profile."""


def normalized_embedding(value: NDArray[np.floating]) -> EmbeddingArray:
    """Validate, flatten, copy, and L2-normalize one embedding."""
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim == 2 and vector.shape[0] == 1:
        vector = vector[0]
    if vector.ndim != 1 or vector.size == 0:
        raise ProfileError("Embedding must be a non-empty one-dimensional vector")
    if not np.isfinite(vector).all():
        raise ProfileError("Embedding contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ProfileError("Embedding must have a finite non-zero norm")
    result = np.asarray(vector / norm, dtype=np.float32).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ReferenceEmbedding:
    """One independently retained reference feature and its provenance."""

    reference: str
    embedding: EmbeddingArray
    detection: FaceDetection
    laplacian_variance: float

    def __post_init__(self) -> None:
        if not self.reference:
            raise ProfileError("Reference provenance cannot be empty")
        object.__setattr__(self, "embedding", normalized_embedding(self.embedding))


@dataclass(frozen=True)
class IdentityProfile:
    """A single designated identity represented by independent references."""

    references: tuple[ReferenceEmbedding, ...]
    _centroid: EmbeddingArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.references:
            raise ProfileError("IdentityProfile requires at least one valid reference")
        dimension = self.references[0].embedding.shape
        if any(reference.embedding.shape != dimension for reference in self.references):
            raise ProfileError("Reference embeddings have inconsistent dimensions")
        centroid = normalized_embedding(
            np.mean(
                np.stack([reference.embedding for reference in self.references]),
                axis=0,
                dtype=np.float64,
            )
        )
        object.__setattr__(self, "_centroid", centroid)

    @property
    def centroid(self) -> EmbeddingArray:
        """Return the normalized mean of normalized references as derived evidence."""
        return self._centroid
