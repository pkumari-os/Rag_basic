"""
phase3/hybrid.py

Phase 3 (Rubric): Hybrid Search + Re-ranking

This module adds:
- Sparse retrieval (BM25) over all chunk texts
- Hybrid fusion: combine dense + sparse signals
- Optional cross-encoder reranking on the fused candidate set

Design goals:
- Works on the existing Phase 1 index + metadata
- Keeps dependencies optional where possible (graceful degradation)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import List, Dict, Tuple, Optional


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class BM25Index:
    corpus: List[List[str]]
    bm25: object


def build_bm25_index(metadata: List[dict]) -> BM25Index:
    """
    Builds a BM25 index over FAISS/Qdrant metadata `text` fields.
    """
    try:
        from rank_bm25 import BM25Okapi
    except Exception as e:
        raise RuntimeError(
            "BM25 is not available. Install dependencies with `pip install rank-bm25`."
        ) from e

    corpus = [_tokenize(m.get("text", "")) for m in metadata]
    bm25 = BM25Okapi(corpus)
    return BM25Index(corpus=corpus, bm25=bm25)


def bm25_search(
    bm25_index: BM25Index,
    metadata: List[dict],
    query: str,
    top_k: int = 10,
) -> List[dict]:
    tokens = _tokenize(query)
    scores = bm25_index.bm25.get_scores(tokens)
    # Higher is better
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    out: List[dict] = []
    for idx, score in ranked:
        item = dict(metadata[idx])
        item["bm25_score"] = float(score)
        out.append(item)
    return out


def _normalize_scores(values: List[float]) -> List[float]:
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    if math.isclose(vmin, vmax):
        return [0.0 for _ in values]
    return [(v - vmin) / (vmax - vmin) for v in values]


def fuse_dense_sparse(
    dense_results: List[dict],
    sparse_results: List[dict],
    alpha: float = 0.6,
    top_k: int = 10,
) -> List[dict]:
    """
    Fuses dense (FAISS/Qdrant) results with BM25 results.

    - Dense scores:
      - FAISS: lower L2 distance is better -> we invert after normalization
      - Qdrant: higher cosine score is better
    - Sparse scores: BM25 higher is better
    """
    # Build key for de-dup: page+chunk_index+type+image_path as available
    def key(r: dict) -> Tuple:
        return (
            r.get("source"),
            r.get("page_number"),
            r.get("chunk_index"),
            r.get("type"),
            r.get("image_path"),
        )

    dense_scores = [float(r.get("score", 0.0)) for r in dense_results]
    # Heuristic: if dense scores look like distances (FAISS), invert
    # FAISS distances are typically >0 and "smaller is better".
    dense_norm = _normalize_scores(dense_scores)
    if dense_scores and (min(dense_scores) >= 0.0):
        # treat as distance: smaller is better => similarity = 1 - norm
        dense_sim = [1.0 - x for x in dense_norm]
    else:
        dense_sim = dense_norm

    sparse_scores = [float(r.get("bm25_score", 0.0)) for r in sparse_results]
    sparse_sim = _normalize_scores(sparse_scores)

    fused: Dict[Tuple, dict] = {}

    for r, sim in zip(dense_results, dense_sim):
        k = key(r)
        rr = fused.get(k, dict(r))
        rr["dense_sim"] = max(float(rr.get("dense_sim", 0.0)), float(sim))
        fused[k] = rr

    for r, sim in zip(sparse_results, sparse_sim):
        k = key(r)
        rr = fused.get(k, dict(r))
        rr["sparse_sim"] = max(float(rr.get("sparse_sim", 0.0)), float(sim))
        fused[k] = rr

    fused_list = list(fused.values())
    for r in fused_list:
        r["hybrid_score"] = alpha * float(r.get("dense_sim", 0.0)) + (1.0 - alpha) * float(
            r.get("sparse_sim", 0.0)
        )

    fused_list.sort(key=lambda x: x.get("hybrid_score", 0.0), reverse=True)
    return fused_list[:top_k]


def cross_encoder_rerank(
    query: str,
    candidates: List[dict],
    top_k: int = 5,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[dict]:
    """
    Optional reranker. If sentence-transformers is unavailable, returns input unchanged.
    """
    try:
        from sentence_transformers import CrossEncoder
    except Exception:
        return candidates[:top_k]

    ce = CrossEncoder(model_name)
    pairs = [(query, c.get("text", "")) for c in candidates]
    scores = ce.predict(pairs)
    scored = []
    for c, s in zip(candidates, scores):
        cc = dict(c)
        cc["rerank_score"] = float(s)
        scored.append(cc)
    scored.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
    return scored[:top_k]

