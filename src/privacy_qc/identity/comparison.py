"""Explicit cosine-similarity evidence for a Phase 2 IdentityProfile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from privacy_qc.identity.domain import IdentityProfile, ProfileError, normalized_embedding


@dataclass(frozen=True)
class ReferenceSimilarity:
    reference: str
    cosine_similarity: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "cosine_similarity": self.cosine_similarity,
        }


@dataclass(frozen=True)
class SimilarityEvidence:
    per_reference: tuple[ReferenceSimilarity, ...]
    max_similarity: float
    best_reference: str
    top_k: tuple[ReferenceSimilarity, ...]
    top_k_mean: float
    centroid_similarity: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": "cosine_similarity",
            "per_reference": [item.as_dict() for item in self.per_reference],
            "best_reference": self.best_reference,
            "max_similarity": self.max_similarity,
            "top_k": [item.as_dict() for item in self.top_k],
            "top_k_mean": self.top_k_mean,
            "centroid_similarity": self.centroid_similarity,
        }


def compare_embedding(
    profile: IdentityProfile,
    candidate: NDArray[np.floating],
    *,
    top_k: int,
) -> SimilarityEvidence:
    """Compare one feature to all references and the derived profile centroid."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ProfileError("top_k must be a positive integer")
    vector = normalized_embedding(candidate)
    if vector.shape != profile.references[0].embedding.shape:
        raise ProfileError("Candidate embedding dimension does not match the profile")
    per_reference = tuple(
        ReferenceSimilarity(
            reference=reference.reference,
            cosine_similarity=float(np.dot(vector, reference.embedding)),
        )
        for reference in profile.references
    )
    ordered = tuple(
        sorted(per_reference, key=lambda item: (-item.cosine_similarity, item.reference))
    )
    selected = ordered[: min(top_k, len(ordered))]
    return SimilarityEvidence(
        per_reference=per_reference,
        max_similarity=ordered[0].cosine_similarity,
        best_reference=ordered[0].reference,
        top_k=selected,
        top_k_mean=sum(item.cosine_similarity for item in selected) / len(selected),
        centroid_similarity=float(np.dot(vector, profile.centroid)),
    )
