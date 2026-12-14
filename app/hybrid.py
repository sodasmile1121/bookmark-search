"""Hybrid retrieval: vector search + BM25 keyword search, merged with Reciprocal Rank Fusion.

All three retrievers share one signature, (query, k, run_id) -> [(post code, score)], so callers
(API, evaluation, a future MCP tool) can switch between them without changes.
Scores are only comparable within one mode: cosine similarity, BM25 score or RRF score.
"""
from app.fusion import rrf
from app.keyword import keyword_search
from app.search import search

CANDIDATES = 20  # how many results each retriever contributes before fusion
MODES = ("vector", "keyword", "hybrid")


def hybrid_search(query: str, k: int, run_id: int) -> list[tuple[str, float]]:
    vector_hits = search(query, CANDIDATES, run_id)
    keyword_hits = keyword_search(query, CANDIDATES, run_id)
    return rrf([vector_hits, keyword_hits])[:k]


def search_by_mode(mode: str, query: str, k: int, run_id: int) -> list[tuple[str, float]]:
    if mode == "vector":
        return search(query, k, run_id)
    if mode == "keyword":
        return keyword_search(query, k, run_id)
    if mode == "hybrid":
        return hybrid_search(query, k, run_id)
    raise ValueError(f"Unknown search mode {mode!r}; expected one of {MODES}")
