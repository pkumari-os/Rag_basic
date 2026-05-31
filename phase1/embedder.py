"""
phase1/embedder.py — Dense embeddings via Vertex AI (text-embedding-005).
"""

import time

from phase1.config import (
    EMBED_BATCH_SIZE,
    EMBED_MAX_RETRIES,
    EMBED_RETRY_DELAY,
    EMBEDDING_MODEL,
    get_genai_client,
)

# Re-export for backward compatibility
__all__ = ["get_genai_client", "embed_texts", "embed_chunks", "EMBEDDING_MODEL"]


def embed_texts(texts: list[str], client=None) -> list[list[float]]:
    """Embed a batch of strings. Returns one vector per input."""
    if client is None:
        client = get_genai_client()

    for attempt in range(1, EMBED_MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
            )
            return [embedding.values for embedding in response.embeddings]
        except Exception as error:
            error_str = str(error)
            if "403" in error_str and "your-gcp-project-id" in error_str:
                raise RuntimeError(
                    "Embedding failed: .env still has placeholder GOOGLE_CLOUD_PROJECT. "
                    "Set your real project ID (see .env.example) and re-run."
                ) from error
            if "403" in error_str or "PERMISSION_DENIED" in error_str:
                raise RuntimeError(
                    "Embedding failed: Vertex AI permission denied. Check GOOGLE_CLOUD_PROJECT in .env, "
                    "run `gcloud auth application-default login`, and enable Vertex AI API on the project."
                ) from error
            is_rate_limit = "429" in error_str or "quota" in error_str.lower()
            if is_rate_limit and attempt < EMBED_MAX_RETRIES:
                print(f"  Rate limit. Waiting {EMBED_RETRY_DELAY}s ({attempt}/{EMBED_MAX_RETRIES})...")
                time.sleep(EMBED_RETRY_DELAY)
            else:
                raise RuntimeError(f"Embedding failed: {error}") from error

    raise RuntimeError("Embedding failed: retries exhausted.")


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """Attach an 'embedding' field to each chunk dict."""
    client = get_genai_client()
    total = len(chunks)
    print(f"Embedding {total} chunks (batch size {EMBED_BATCH_SIZE})...")

    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        vectors = embed_texts([c["text"] for c in batch], client)
        for chunk, vector in zip(batch, vectors):
            chunk["embedding"] = vector
        print(f"  {min(start + EMBED_BATCH_SIZE, total)}/{total}")

    print("Embedding complete.")
    return chunks
