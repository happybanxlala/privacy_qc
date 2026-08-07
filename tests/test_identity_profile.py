from __future__ import annotations

import numpy as np
import pytest

from privacy_qc.detection import FaceDetection
from privacy_qc.identity import IdentityProfile, ProfileError, ReferenceEmbedding, compare_embedding

DETECTION = FaceDetection(
    bounding_box=(0.0, 0.0, 100.0, 100.0),
    landmarks=((1.0, 1.0), (2.0, 1.0), (1.5, 2.0), (1.0, 3.0), (2.0, 3.0)),
    confidence=0.99,
)


def _reference(name: str, vector: list[float]) -> ReferenceEmbedding:
    return ReferenceEmbedding(name, np.asarray(vector, dtype=np.float32), DETECTION, 100.0)


def test_profile_retains_independent_embeddings_and_provenance() -> None:
    profile = IdentityProfile((_reference("front.png", [1, 0]), _reference("side.png", [0, 1])))

    assert [item.reference for item in profile.references] == ["front.png", "side.png"]
    assert len(profile.references) == 2
    assert np.allclose(profile.references[0].embedding, [1, 0])
    assert np.allclose(profile.references[1].embedding, [0, 1])
    assert np.allclose(profile.centroid, [2**-0.5, 2**-0.5])
    assert profile.centroid is not profile.references[0].embedding


def test_similarity_evidence_math_and_ordering() -> None:
    profile = IdentityProfile(
        (
            _reference("front.png", [1, 0]),
            _reference("diagonal.png", [1, 1]),
            _reference("side.png", [0, 1]),
        )
    )

    evidence = compare_embedding(profile, np.asarray([1, 0], dtype=np.float32), top_k=2)

    scores = {item.reference: item.cosine_similarity for item in evidence.per_reference}
    assert scores["front.png"] == pytest.approx(1.0)
    assert scores["diagonal.png"] == pytest.approx(2**-0.5)
    assert scores["side.png"] == pytest.approx(0.0)
    assert evidence.max_similarity == pytest.approx(1.0)
    assert evidence.max_similarity == max(item.cosine_similarity for item in evidence.per_reference)
    assert evidence.best_reference == "front.png"
    assert [item.reference for item in evidence.top_k] == ["front.png", "diagonal.png"]
    assert evidence.top_k_mean == pytest.approx((1 + 2**-0.5) / 2)
    assert evidence.centroid_similarity == pytest.approx(2**-0.5)


def test_top_k_larger_than_gallery_uses_all_references() -> None:
    profile = IdentityProfile((_reference("only.png", [2, 0]),))

    evidence = compare_embedding(profile, np.asarray([4, 0], dtype=np.float32), top_k=10)

    assert len(evidence.top_k) == 1
    assert evidence.top_k_mean == pytest.approx(1.0)
    assert evidence.centroid_similarity == pytest.approx(1.0)


@pytest.mark.parametrize("top_k", [0, -1])
def test_nonpositive_top_k_fails_explicitly(top_k: int) -> None:
    profile = IdentityProfile((_reference("only.png", [1, 0]),))

    with pytest.raises(ProfileError, match="positive integer"):
        compare_embedding(profile, np.asarray([1, 0], dtype=np.float32), top_k=top_k)


@pytest.mark.parametrize(
    "vector",
    [np.asarray([np.nan, 1]), np.asarray([np.inf, 1]), np.asarray([0, 0])],
)
def test_nonfinite_or_zero_embeddings_fail_explicitly(vector: np.ndarray) -> None:
    with pytest.raises(ProfileError):
        _reference("bad.png", vector.tolist())


def test_profile_rejects_inconsistent_dimensions() -> None:
    with pytest.raises(ProfileError, match="inconsistent"):
        IdentityProfile((_reference("a.png", [1, 0]), _reference("b.png", [1, 0, 0])))


def test_nonfinite_candidate_fails_explicitly() -> None:
    profile = IdentityProfile((_reference("only.png", [1, 0]),))

    with pytest.raises(ProfileError, match="non-finite"):
        compare_embedding(profile, np.asarray([np.nan, 0]), top_k=1)
