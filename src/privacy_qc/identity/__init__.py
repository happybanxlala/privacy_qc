"""Phase 2 reference galleries and static-image similarity evidence."""

from privacy_qc.identity.comparison import SimilarityEvidence, compare_embedding
from privacy_qc.identity.domain import (
    IdentityProfile,
    ProfileError,
    ReferenceEmbedding,
)
from privacy_qc.identity.gallery import (
    GalleryError,
    GalleryResult,
    ImageRejectionReason,
    build_reference_gallery,
    compare_candidate_image,
)

__all__ = [
    "GalleryError",
    "GalleryResult",
    "IdentityProfile",
    "ImageRejectionReason",
    "ProfileError",
    "ReferenceEmbedding",
    "SimilarityEvidence",
    "build_reference_gallery",
    "compare_candidate_image",
    "compare_embedding",
]
