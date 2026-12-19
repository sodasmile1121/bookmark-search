"""Turn text into vectors. That is all it does; it never touches the database.

torch and sentence-transformers are imported on first use, not at import time: importing this module (for the model
name, or from a test) is instant and works without them installed.
"""
import os

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
DIM = 1024  # dimension of bge-m3; change the schema's vector(N) when switching models

_model = None


def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _get():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device=_device())
    return _model


def embed(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Return normalized (unit-length) vectors, so cosine distance and inner product rank identically.
    Queries and documents must use the same model. bge-m3 needs no query prefix."""
    vecs = _get().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 32)
    return vecs.tolist()
