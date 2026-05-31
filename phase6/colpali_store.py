"""
phase6/colpali_store.py

Phase 6: ColPali-like vector store using Qdrant + MaxSim retrieval.

Architecture overview
---------------------
ColPali (2024) introduced a vision-language model that encodes each
document-page *patch* independently, yielding one embedding vector per
patch instead of one per page.  At query time, a "MaxSim" operator
(borrowed from ColBERT) scores each page as the maximum cosine similarity
over all of its patch embeddings:

    score(page P, query q) = max_{p ∈ patches(P)} cosine(q, p)

This module implements the same idea on top of existing Qdrant + Google
text embeddings:

1. **Patch ingestion** (done by phase6/run_ingestion.py):
   - Each page image is split into patches (phase6/patch_extractor.py).
   - Gemini Multimodal describes each patch → text description.
   - Text embedding model encodes the description → patch vector.
   - Vectors + metadata stored in a dedicated Qdrant collection.

2. **MaxSim retrieval** (this module, `maxsim_search`):
   - Query vector is matched against all patch embeddings.
   - Patches grouped by page; each page scored by its max-matching patch.
   - Top pages returned with contributing patch details for attribution.

3. **Persistence** (load_patch_index / build_patch_collection):
   - Embeddings saved to data/phase6_patches/embeddings.npy
   - Metadata saved to data/phase6_patches/metadata.json
   - On Streamlit startup the collection is rebuilt from disk if Qdrant
     is running in-memory mode (no persistence across restarts).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

PATCH_COLLECTION = "ifc_colpali_patches"
PHASE6_DIR = Path("data/phase6_patches")
PHASE6_METADATA_FILE = PHASE6_DIR / "metadata.json"
PHASE6_EMBEDDINGS_FILE = PHASE6_DIR / "embeddings.npy"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


def get_qdrant_client() -> QdrantClient:
    """Returns a Qdrant client (persistent if QDRANT_HOST is set, else in-memory)."""
    host = os.getenv("QDRANT_HOST")
    port = os.getenv("QDRANT_PORT")
    if host:
        return QdrantClient(host=host, port=int(port or 6333))
    return QdrantClient(":memory:")


# ---------------------------------------------------------------------------
# Build / persist
# ---------------------------------------------------------------------------


def build_patch_collection(
    client: QdrantClient,
    patch_records: list[dict],
    embedding_dim: int,
) -> None:
    """
    Creates (or recreates) the patch collection and upserts all records.

    Each record requires keys:
      embedding, page_number, patch_id, row, col, bbox,
      description, source, image_path
    """
    client.recreate_collection(
        collection_name=PATCH_COLLECTION,
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=i,
            vector=record["embedding"],
            payload={
                "page_number": record["page_number"],
                "patch_id": record["patch_id"],
                "row": record["row"],
                "col": record["col"],
                "bbox": record["bbox"],
                "description": record.get("description", ""),
                "source": record.get("source", "ifc-annual-report-2024-financials.pdf"),
                "image_path": record.get("image_path", ""),
            },
        )
        for i, record in enumerate(patch_records)
    ]

    client.upsert(collection_name=PATCH_COLLECTION, points=points)
    print(f"Upserted {len(points)} patch vectors into '{PATCH_COLLECTION}'.")


def save_patch_index(patch_records: list[dict]) -> None:
    """
    Persists patch metadata and embeddings to disk so the Qdrant collection
    can be rebuilt without re-running Gemini/embedder on every app restart.
    """
    PHASE6_DIR.mkdir(parents=True, exist_ok=True)

    # Save metadata (without embeddings — those go in the .npy file)
    meta = [{k: v for k, v in r.items() if k != "embedding"} for r in patch_records]
    with open(PHASE6_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Save embeddings as numpy array
    embeddings = np.array([r["embedding"] for r in patch_records], dtype=np.float32)
    np.save(str(PHASE6_EMBEDDINGS_FILE), embeddings)
    print(f"Phase 6 index saved: {len(patch_records)} patches → {PHASE6_DIR}")


def load_patch_index() -> tuple[list[dict], np.ndarray] | tuple[None, None]:
    """
    Loads patch metadata and embeddings from disk.

    Returns:
        (metadata_list, embeddings_array) or (None, None) if not found.
    """
    if not PHASE6_METADATA_FILE.exists() or not PHASE6_EMBEDDINGS_FILE.exists():
        return None, None

    with open(PHASE6_METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    embeddings = np.load(str(PHASE6_EMBEDDINGS_FILE))
    return metadata, embeddings


# ---------------------------------------------------------------------------
# Collection availability helper
# ---------------------------------------------------------------------------


def collection_ready(client: QdrantClient) -> bool:
    """
    Returns True if the patch collection exists and is populated.

    If Qdrant is in-memory and the collection was lost (restart), it attempts
    to rebuild it from disk automatically before returning.
    """
    try:
        existing = {c.name for c in client.get_collections().collections}
        if PATCH_COLLECTION in existing:
            info = client.get_collection(PATCH_COLLECTION)
            if info.points_count and info.points_count > 0:
                return True
    except Exception:
        pass

    # Try rebuilding from disk
    metadata, embeddings = load_patch_index()
    if metadata is None or embeddings is None:
        return False

    embedding_dim = embeddings.shape[1]
    for i, m in enumerate(metadata):
        m["embedding"] = embeddings[i].tolist()
    build_patch_collection(client, metadata, embedding_dim)
    print(f"Phase 6: Rebuilt patch collection from disk ({len(metadata)} patches).")
    return True


# ---------------------------------------------------------------------------
# MaxSim retrieval
# ---------------------------------------------------------------------------


def maxsim_search(
    query_vector: list[float],
    client: QdrantClient,
    top_k_pages: int = 3,
    overretrieve: int = 40,
) -> list[dict]:
    """
    ColPali-style MaxSim retrieval.

    Steps:
    1. Retrieve the top `overretrieve` patch matches from Qdrant by cosine similarity.
    2. Group patches by their source page.
    3. Score each page as max(cosine_similarity) across its patches.
    4. Return top_k_pages pages sorted by score, including per-patch attribution data.

    This "late interaction" aggregation is analogous to ColBERT's MaxSim
    operator — it rewards pages that have at least one highly relevant patch,
    rather than requiring the entire page to be relevant.

    Args:
        query_vector:  Dense embedding of the user's query.
        client:        Active QdrantClient with the patch collection loaded.
        top_k_pages:   Number of pages to return.
        overretrieve:  How many raw patch hits to fetch before grouping.

    Returns:
        A list of page-level dicts, each with:
        - page_number, score (MaxSim), image_path, source, description
        - contributing_patches: list of the best-matching patches
          (each with patch_id, row, col, bbox, score, description)
    """
    try:
        response = client.query_points(
            collection_name=PATCH_COLLECTION,
            query=query_vector,
            limit=overretrieve,
        )
        hits = response.points
    except Exception as exc:
        print(f"MaxSim search failed: {exc}")
        return []

    # Group by page
    page_groups: dict[int, list] = {}
    for hit in hits:
        page_num = hit.payload.get("page_number", 0)
        page_groups.setdefault(page_num, []).append(hit)

    # Score each page by its maximum-similarity patch (MaxSim operator)
    page_scores: list[dict] = []
    for page_num, page_hits in page_groups.items():
        # Sort patches by score descending; pick top-3 for attribution display
        page_hits.sort(key=lambda h: h.score, reverse=True)
        max_score = page_hits[0].score

        page_scores.append(
            {
                "page_number": page_num,
                "score": max_score,
                "image_path": page_hits[0].payload.get("image_path", ""),
                "source": page_hits[0].payload.get("source", ""),
                "description": page_hits[0].payload.get("description", ""),
                "contributing_patches": [
                    {
                        "patch_id": h.payload.get("patch_id", ""),
                        "row": h.payload.get("row", 0),
                        "col": h.payload.get("col", 0),
                        "bbox": h.payload.get("bbox", []),
                        "score": round(h.score, 4),
                        "description": h.payload.get("description", ""),
                    }
                    for h in page_hits[:3]
                ],
            }
        )

    page_scores.sort(key=lambda x: x["score"], reverse=True)
    return page_scores[:top_k_pages]
