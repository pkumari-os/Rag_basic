"""
phase1/faiss_store.py

Builds, saves, and loads a FAISS (Facebook AI Similarity Search) vector index.

What is FAISS?
- A library for efficient nearest-neighbour search over dense vectors.
- Runs entirely in memory on your local machine — no server needed.
- Fast and lightweight; ideal for prototyping and offline search.

What gets saved to disk:
- faiss.index  : The FAISS binary index (the actual vectors).
- metadata.json: The list of chunk dicts (text + page_number + source) so we can
                 look up the original text once FAISS returns an index position.

Limitation vs Qdrant:
- FAISS has no built-in metadata filtering. All filtering must be done manually
  after the search result is returned.
"""

import os
import json
import numpy as np
import faiss
from pathlib import Path


# Directory where the FAISS index and metadata file will be persisted
FAISS_INDEX_DIR = Path("data/faiss_index")
FAISS_INDEX_FILE = FAISS_INDEX_DIR / "faiss.index"
FAISS_METADATA_FILE = FAISS_INDEX_DIR / "metadata.json"


def build_and_save_faiss_index(chunks: list[dict]) -> faiss.IndexFlatL2:
    """
    Builds a FAISS L2 (Euclidean distance) index from the embedded chunks
    and persists both the index and the metadata to disk.

    Args:
        chunks: List of chunk dicts, each must have an "embedding" key
                (list[float]) added by the embedder step.

    Returns:
        The built FAISS index object.
    """
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Stack all embedding vectors into a 2D numpy array (num_chunks × embedding_dim)
    vectors = np.array([chunk["embedding"] for chunk in chunks], dtype=np.float32)
    embedding_dim = vectors.shape[1]

    print(f"Building FAISS index: {len(chunks)} vectors, dimension={embedding_dim}")

    # IndexFlatL2 performs exact (brute-force) L2 distance search — simple and accurate
    index = faiss.IndexFlatL2(embedding_dim)
    index.add(vectors)

    # Save the FAISS binary index
    faiss.write_index(index, str(FAISS_INDEX_FILE))
    print(f"FAISS index saved to: {FAISS_INDEX_FILE}")

    # Save metadata separately so we can map index positions back to chunk text
    metadata = [
        {
            "text": chunk["text"],
            "page_number": chunk["page_number"],
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "type": chunk.get("type", "text"),
            "image_path": chunk.get("image_path"),
            "section_hint": chunk.get("section_hint"),
        }
        for chunk in chunks
    ]
    with open(FAISS_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Metadata saved to: {FAISS_METADATA_FILE}")

    return index


def load_faiss_index() -> tuple[faiss.IndexFlatL2, list[dict]]:
    """
    Loads the persisted FAISS index and metadata from disk.

    Returns:
        A tuple of (faiss_index, metadata_list).

    Raises:
        FileNotFoundError: If the index or metadata file has not been created yet.
                           Run run_ingestion.py first.
    """
    if not FAISS_INDEX_FILE.exists() or not FAISS_METADATA_FILE.exists():
        raise FileNotFoundError(
            "FAISS index not found. Please run `python phase1/run_ingestion.py` first."
        )

    index = faiss.read_index(str(FAISS_INDEX_FILE))

    with open(FAISS_METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"FAISS index loaded: {index.ntotal} vectors.")
    return index, metadata


def search_faiss(
    query_vector: list[float],
    index: faiss.IndexFlatL2,
    metadata: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """
    Finds the top-k most similar chunks to a query embedding using FAISS.

    Args:
        query_vector: The embedding of the user's question (list of floats).
        index:        A loaded FAISS index.
        metadata:     The metadata list aligned with the FAISS index positions.
        top_k:        Number of results to return.

    Returns:
        A list of chunk dicts (text, page_number, source) sorted by similarity.
    """
    query_array = np.array([query_vector], dtype=np.float32)

    # D = distances, I = index positions of the top_k nearest neighbours
    distances, indices = index.search(query_array, top_k)

    results = []
    for distance, idx in zip(distances[0], indices[0]):
        if idx == -1:
            # FAISS returns -1 if there are fewer results than top_k
            continue
        result = dict(metadata[idx])
        result["score"] = float(distance)  # Lower distance = more similar
        results.append(result)

    return results
