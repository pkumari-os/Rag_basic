"""
phase1/retriever.py

The retriever is the "search engine" of the RAG pipeline.

Given a user's question, it:
1. Embeds the question into a vector using the same model used during ingestion.
2. Searches FAISS or Qdrant to find the top-k most semantically similar chunks.
3. Returns those chunks as the "context" that the LLM will read to answer.

This module is the bridge between the vector stores and the generator.
It abstracts away the difference between FAISS and Qdrant behind a single
`retrieve()` function, so the rest of the app does not need to know which
store is being used.
"""

import faiss
from qdrant_client import QdrantClient

from phase1.embedder import embed_texts, get_genai_client
from phase1.faiss_store import search_faiss
from phase1.qdrant_store import search_qdrant


def retrieve(
    query: str,
    store: str = "faiss",
    faiss_index: faiss.IndexFlatL2 | None = None,
    faiss_metadata: list[dict] | None = None,
    qdrant_client: QdrantClient | None = None,
    top_k: int = 5,
    page_range: tuple[int, int] | None = None,
    use_hybrid: bool = False,
    use_rerank: bool = False,
) -> list[dict]:
    """
    Finds the most relevant document chunks for a given user query.

    Args:
        query:          The user's natural-language question.
        store:          Which vector store to query: "faiss" or "qdrant".
        faiss_index:    A loaded FAISS index (required if store="faiss").
        faiss_metadata: Metadata list aligned with the FAISS index.
        qdrant_client:  A live QdrantClient (required if store="qdrant").
        top_k:          Number of chunks to retrieve.
        page_range:     Optional (min_page, max_page) to filter Qdrant results.

    Returns:
        A list of the top-k matching chunk dicts, each containing:
        - "text":        The chunk's content.
        - "page_number": The source page number.
        - "source":      The source PDF file name.
        - "score":       The similarity score from the vector store.

    Raises:
        ValueError: If an unsupported store is specified.
    """
    # Step 1: Embed the user query using the same model used during ingestion
    genai_client = get_genai_client()
    query_vectors = embed_texts([query], genai_client)
    query_vector = query_vectors[0]

    # Step 2: Search the selected vector store (dense)
    if store == "faiss":
        if faiss_index is None or faiss_metadata is None:
            raise ValueError("faiss_index and faiss_metadata must be provided when store='faiss'.")
        dense_results = search_faiss(query_vector, faiss_index, faiss_metadata, top_k=top_k)
        metadata_for_sparse = faiss_metadata

    elif store == "qdrant":
        if qdrant_client is None:
            raise ValueError("qdrant_client must be provided when store='qdrant'.")
        dense_results = search_qdrant(query_vector, qdrant_client, top_k=top_k, page_range=page_range)
        # For sparse, we still rely on FAISS metadata file shape (passed by caller when available)
        metadata_for_sparse = faiss_metadata or []

    else:
        raise ValueError(f"Unknown store '{store}'. Choose 'faiss' or 'qdrant'.")

    # Optional Phase 3: Hybrid + Re-ranking
    if not use_hybrid and not use_rerank:
        return dense_results

    fused = dense_results
    if use_hybrid:
        try:
            from phase3.hybrid import build_bm25_index, bm25_search, fuse_dense_sparse

            bm25_idx = build_bm25_index(metadata_for_sparse)
            sparse_results = bm25_search(
                bm25_idx, metadata_for_sparse, query=query, top_k=max(20, top_k * 4)
            )
            fused = fuse_dense_sparse(
                dense_results, sparse_results, alpha=0.6, top_k=max(20, top_k * 4)
            )
        except RuntimeError as e:
            if "BM25" in str(e):
                print("Warning: BM25 unavailable — using dense results only. Run: pip install rank-bm25")
            else:
                raise

    if use_rerank:
        from phase3.hybrid import cross_encoder_rerank

        reranked = cross_encoder_rerank(query=query, candidates=fused, top_k=top_k)
        return reranked

    return fused[:top_k]


def format_context(results: list[dict]) -> str:
    """
    Formats retrieved chunks into a single readable context string for the LLM.

    Each chunk is labelled with its source and page number so the LLM can
    ground its answers in specific parts of the document.

    Args:
        results: A list of chunk dicts returned by `retrieve()`.

    Returns:
        A formatted multi-line string ready to be injected into the LLM prompt.
    """
    context_parts = []
    for i, result in enumerate(results, start=1):
        # Include image path in the header if it exists
        img_info = f" | Image: {result['image_path']}" if result.get("type") == "image" else ""
        header = f"[Chunk {i} | Page {result['page_number']} | {result['source']}{img_info}]"
        context_parts.append(f"{header}\n{result['text']}")

    return "\n\n".join(context_parts)


def search_ifc_report(query: str) -> str:
    """
    Search the IFC Annual Report 2024 for specific financial information.
    Use this tool whenever you need factual data about IFC's performance, regions, or investments.
    
    Args:
        query: The search query (e.g., 'Total commitments in FY24' or 'Africa investment trends').
    
    Returns:
        A string containing the most relevant excerpts from the report.
    """
    from phase1.faiss_store import load_faiss_index
    
    # Load index (this happens once per call, but in production we'd use a singleton)
    index, metadata = load_faiss_index()
    
    results = retrieve(
        query=query,
        store="faiss",
        faiss_index=index,
        faiss_metadata=metadata,
        top_k=5
    )
    
    return format_context(results)
