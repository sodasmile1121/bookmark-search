"""Rank fusion. Pure functions only: no database, no models."""
from collections import defaultdict


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion.

    Each ranking is a best-first list of (post code, score). Only the rank position is used, never the
    score, so rankings whose scores live on different scales (cosine similarity vs BM25) can be merged
    without normalising anything. A post earns 1 / (k + rank) from every ranking it appears in; posts
    that rank well in several rankings rise to the top. k=60 is the commonly used default.
    Ties keep first-seen order, so the result is deterministic.
    """
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (code, _score) in enumerate(ranking, start=1):
            fused[code] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: -item[1])
