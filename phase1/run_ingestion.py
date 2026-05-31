"""
phase1/run_ingestion.py

One-time script to ingest the IFC Annual Report PDF and build the vector indexes.

Run this ONCE before starting the Streamlit app:
    python phase1/run_ingestion.py

What it does, step by step:
  1. Extract text from every page of the PDF (ingestion).
  2. Clean and chunk the text (chunking).
  3. Generate embeddings for every chunk (embedder).
  4. Save embeddings + metadata to disk (for FAISS and Qdrant reuse).
  5. Build and persist the FAISS index.
  6. Build the in-memory Qdrant collection and confirm it works.

After this script completes, the Streamlit app can load the pre-built
FAISS index instantly without re-embedding anything.

Note: Embedding ~500+ chunks may take a few minutes depending on API quota.
"""

import os
import sys
import time
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Make sure Python can find the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from phase1.chunking import chunk_documents
from phase1.embedder import embed_chunks
from phase1.faiss_store import build_and_save_faiss_index, FAISS_INDEX_DIR, FAISS_METADATA_FILE
from phase1.qdrant_store import get_qdrant_client, build_qdrant_collection


# Path to the IFC PDF — adjust if you store it elsewhere
PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "ifc-annual-report-2024-financials.pdf")

# Path to save raw embeddings so Qdrant can be rebuilt without re-calling the API
EMBEDDINGS_FILE = FAISS_INDEX_DIR / "embeddings.npy"


def run_ingestion_pipeline():
    print("=" * 60)
    print("  Phase 1 — Ingestion Pipeline")
    print("=" * 60)

    from phase1.config import validate_gcp_config

    project, location = validate_gcp_config()
    print(f"Vertex AI: project={project}, location={location}")

    start_time = time.time()

    # ------------------------------------------------------------------
    # Step 1: Extract text and images from PDF
    # ------------------------------------------------------------------
    print("\n[Step 1/5] Extracting multimodal content from PDF...")
    from phase1.ingestion import extract_content_multimodal
    from phase1.embedder import get_genai_client
    genai_client = get_genai_client()
    pages = extract_content_multimodal(PDF_PATH, genai_client)

    # Tables → structured JSON/MD + indexable documents (data parsing requirement)
    from phase1.table_extraction import extract_tables_from_pdf, table_records_to_documents
    from phase1.ingestion import PageDocument

    print("\n[Step 1b] Extracting tables to data/tables/ ...")
    table_records = extract_tables_from_pdf(Path(PDF_PATH))
    for td in table_records_to_documents(table_records):
        pages.append(
            PageDocument(
                page_number=td["page_number"],
                source=td["source"],
                text=td["text"],
                type="table",
            )
        )

    # ------------------------------------------------------------------
    # Step 2: Clean and chunk the extracted text
    # ------------------------------------------------------------------
    print("\n[Step 2/5] Chunking extracted text...")
    chunks = chunk_documents(pages)

    # ------------------------------------------------------------------
    # Step 3: Generate embeddings for all chunks
    # ------------------------------------------------------------------
    print("\n[Step 3/5] Generating embeddings (this may take a few minutes)...")
    chunks = embed_chunks(chunks)

    # ------------------------------------------------------------------
    # Step 4: Persist embeddings and metadata to disk
    # ------------------------------------------------------------------
    print("\n[Step 4/5] Saving embeddings and metadata to disk...")
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Save raw numpy embeddings (used by Qdrant to avoid re-embedding on app start)
    embedding_matrix = np.array([c["embedding"] for c in chunks], dtype=np.float32)
    np.save(str(EMBEDDINGS_FILE), embedding_matrix)
    print(f"  Embeddings saved: {EMBEDDINGS_FILE}")

    # Build and save FAISS index (also saves metadata.json internally)
    print("\n[Step 5/5] Building FAISS index...")
    build_and_save_faiss_index(chunks)

    # ------------------------------------------------------------------
    # Step 5: Build Qdrant collection to verify everything works
    # ------------------------------------------------------------------
    print("\nBuilding Qdrant collection (in-memory, for verification)...")
    embedding_dim = embedding_matrix.shape[1]
    qdrant_client = get_qdrant_client()
    build_qdrant_collection(qdrant_client, chunks, embedding_dim)

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"  Ingestion complete! Total time: {elapsed:.1f} seconds")
    print(f"  Chunks indexed : {len(chunks)}")
    print(f"  FAISS index    : {FAISS_INDEX_DIR / 'faiss.index'}")
    print(f"  Metadata file  : {FAISS_METADATA_FILE}")
    print(f"  Embeddings file: {EMBEDDINGS_FILE}")
    print("=" * 60)
    print("\nYou can now start the app with:")
    print("  streamlit run phase1/app.py")


if __name__ == "__main__":
    run_ingestion_pipeline()
