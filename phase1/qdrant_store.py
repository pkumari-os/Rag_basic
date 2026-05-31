"""
phase1/qdrant_store.py

Builds and queries a Qdrant vector store, running locally in-memory mode.

What is Qdrant?
- A production-grade vector database with a rich API for filtering, collections,
  and payload management.
- Unlike FAISS, Qdrant stores metadata (called "payload") directly alongside the
  vectors, making metadata filtering a first-class feature.
- Can run as a Docker container (for persistence) or in-memory (for testing).

Mode used here:
- QdrantClient(":memory:") — runs entirely in RAM; no Docker required for Phase 1.
- This is great for learning but data is lost when the process ends.
- A later phase can swap to a Docker-backed Qdrant with a single line change.

Key difference vs FAISS:
- Qdrant lets you filter results by payload fields (e.g., page_number range)
  directly within the search call, before results are returned. FAISS cannot.
"""

import os
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    Range,
)


# Name of the collection inside Qdrant — think of it like a table name
COLLECTION_NAME = "ifc_report_phase1"


def get_qdrant_client() -> QdrantClient:
    """
    Creates and returns a Qdrant client running in in-memory mode.

    To switch to a persistent Docker-backed instance, replace with:
        QdrantClient(host="localhost", port=6333)
    """
    host = os.getenv("QDRANT_HOST")
    port = os.getenv("QDRANT_PORT")
    if host:
        return QdrantClient(host=host, port=int(port or 6333))
    return QdrantClient(":memory:")


def build_qdrant_collection(
    client: QdrantClient,
    chunks: list[dict],
    embedding_dim: int,
) -> None:
    """
    Creates a Qdrant collection and upserts all embedded chunks into it.

    Each chunk becomes a "point" in Qdrant with:
    - id:      A unique integer ID.
    - vector:  The dense embedding.
    - payload: The chunk's metadata (text, page_number, source, chunk_index).

    Args:
        client:        An active QdrantClient instance.
        chunks:        List of chunk dicts (must include "embedding").
        embedding_dim: The dimensionality of the embedding vectors.
    """
    # Create a fresh collection with cosine distance (good for semantic similarity)
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
    )
    print(f"Qdrant collection '{COLLECTION_NAME}' created.")

    # Build a list of PointStruct objects — Qdrant's data format
    points = [
        PointStruct(
            id=i,
            vector=chunk["embedding"],
            payload={
                "text": chunk["text"],
                "page_number": chunk["page_number"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "type": chunk.get("type", "text"),
                "image_path": chunk.get("image_path"),
                "section_hint": chunk.get("section_hint"),
            },
        )
        for i, chunk in enumerate(chunks)
    ]

    # Upsert in one batch — efficient for bulk loading
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Upserted {len(points)} points into Qdrant collection.")


def search_qdrant(
    query_vector: list[float],
    client: QdrantClient,
    top_k: int = 5,
    page_range: tuple[int, int] | None = None,
) -> list[dict]:
    """
    Finds the top-k most relevant chunks in Qdrant using cosine similarity.

    Supports optional metadata filtering by page number range — a capability
    that FAISS does not offer natively.

    Args:
        query_vector: The embedding of the user's question.
        client:       An active QdrantClient instance.
        top_k:        Number of results to return.
        page_range:   Optional (min_page, max_page) tuple to restrict results
                      to a specific page range (e.g., (10, 20)).

    Returns:
        A list of chunk dicts (text, page_number, source, score).
    """
    # Build a filter only if a page range was requested
    query_filter = None
    if page_range is not None:
        min_page, max_page = page_range
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="page_number",
                    range=Range(gte=min_page, lte=max_page),
                )
            ]
        )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        query_filter=query_filter,
    )
    hits = response.points

    results = []
    for hit in hits:
        result = {
            "text": hit.payload["text"],
            "page_number": hit.payload["page_number"],
            "source": hit.payload["source"],
            "score": hit.score,
            "type": hit.payload.get("type", "text"),
            "image_path": hit.payload.get("image_path")
        }
        results.append(result)

    return results
