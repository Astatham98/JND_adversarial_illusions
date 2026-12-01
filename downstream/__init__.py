"""Stage 2 downstream task pipelines attached to ImageBind and AudioCLIP embeddings."""

from downstream.projectors import EmbeddingMLPProjector, load_projector, projector_loss

__all__ = [
    "EmbeddingMLPProjector",
    "load_projector",
    "projector_loss",
]
