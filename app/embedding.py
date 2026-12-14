"""Turn text into vectors. That is all it does; it never touches the database."""
import os

import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
DIM = 1024  # dimension of bge-m3; change the schema's vector(N) when switching models


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


_model: SentenceTransformer | None = None


def _get() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device=_device())
    return _model


def embed(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Return normalized (unit-length) vectors, so cosine distance and inner product rank identically.
    Queries and documents must use the same model. bge-m3 needs no query prefix."""
    vecs = _get().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 32)
    return vecs.tolist()
