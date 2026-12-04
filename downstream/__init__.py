"""Stage 2 downstream task pipelines attached to ImageBind and AudioCLIP embeddings."""

from downstream.embeddings import extract_and_save_embeddings
from downstream.projectors import EmbeddingMLPProjector, load_projector, projector_loss

__all__ = [
    "EmbeddingMLPProjector",
    "extract_and_save_embeddings",
    "load_projector",
    "projector_loss",
]
