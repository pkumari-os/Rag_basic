import os
import json
import faiss
import numpy as np
import sys
from pathlib import Path
from dotenv import load_dotenv

# Make sure Python can find the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from phase1.faiss_store import load_faiss_index, FAISS_INDEX_FILE, FAISS_METADATA_FILE, FAISS_INDEX_DIR
from phase1.embedder import embed_texts, get_genai_client

SUMMARIES_PATH = "data/multimodal_summaries.json"
EMBEDDINGS_FILE = FAISS_INDEX_DIR / "embeddings.npy"

def index_multimodal_data():
    load_dotenv()
    if not os.path.exists(SUMMARIES_PATH):
        print(f"ERROR: {SUMMARIES_PATH} not found. Run phase3/multimodal_ingestion.py first.")
        return

    with open(SUMMARIES_PATH, "r") as f:
        summaries_data = json.load(f)

    print(f"Loading {len(summaries_data)} visual summaries...")
    
    # Load existing FAISS index and metadata
    index, metadata = load_faiss_index()
    
    # Load existing embeddings matrix
    if os.path.exists(EMBEDDINGS_FILE):
        existing_embeddings = np.load(str(EMBEDDINGS_FILE))
    else:
        existing_embeddings = None
    
    # Extract summaries to embed
    summaries = [item["summary"] for item in summaries_data]
    
    # Embed summaries
    client = get_genai_client()
    print(f"Generating embeddings for {len(summaries)} visual summaries...")
    new_vectors = embed_texts(summaries, client)
    new_vectors_array = np.array(new_vectors, dtype=np.float32)
    
    # Add to FAISS index
    index.add(new_vectors_array)
    print(f"Added vectors to FAISS index. New total: {index.ntotal}")
    
    # Update metadata
    for i, item in enumerate(summaries_data):
        metadata.append({
            "text": item["summary"],
            "page_number": item["page_number"],
            "source": "ifc-annual-report-2024-financials.pdf",
            "type": "image",
            "image_path": item["image_path"],
            "chunk_index": 999 + i  # High index to avoid collision with text chunks
        })
        
    # Update embeddings matrix
    if existing_embeddings is not None:
        updated_embeddings = np.vstack([existing_embeddings, new_vectors_array])
    else:
        updated_embeddings = new_vectors_array
        
    # Save everything back to disk
    print("Persisting updated index and metadata to disk...")
    faiss.write_index(index, str(FAISS_INDEX_FILE))
    
    with open(FAISS_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        
    np.save(str(EMBEDDINGS_FILE), updated_embeddings)
    
    print("=" * 60)
    print("  Multimodal Indexing Complete!")
    print(f"  Total Vectors in Index: {index.ntotal}")
    print(f"  Image Chunks Added: {len(summaries_data)}")
    print("=" * 60)

if __name__ == "__main__":
    index_multimodal_data()
