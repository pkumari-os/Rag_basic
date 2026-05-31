"""
phase1/chunking.py

Cleans and splits extracted page text into smaller, overlapping chunks.
These chunks are the units that get embedded and stored in the vector database.

Why chunking?
- LLMs have a limited context window; you cannot feed in the entire PDF.
- Smaller chunks mean more targeted retrieval — the retrieved chunk is more
  likely to contain exactly the information needed to answer the question.

Strategy used:
- RecursiveCharacterTextSplitter from LangChain: tries to split on paragraph
  breaks first, then sentences, then words, to keep context coherent.
- Overlap of 200 characters ensures information at chunk boundaries is not lost.
"""

import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from phase1.ingestion import PageDocument


# --- Configuration ---
# chunk_size: target length in characters per chunk (~300-500 words)
# chunk_overlap: characters shared between adjacent chunks to preserve context
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def clean_text(raw_text: str) -> str:
    """
    Applies basic cleaning to raw PDF-extracted text.

    - Collapses multiple consecutive blank lines into a single one.
    - Strips leading/trailing whitespace per line.
    - Removes hyphenation artifacts from line-wrapped words (e.g. "finan-\ncial").

    Args:
        raw_text: The raw string extracted from a PDF page.

    Returns:
        A cleaned string ready for chunking.
    """
    # Fix hyphenated word-wraps (e.g. "finan-\ncial" → "financial")
    text = re.sub(r"-\n", "", raw_text)

    # Replace multiple blank lines with a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    return text.strip()


def chunk_documents(pages: list[PageDocument]) -> list[dict]:
    """
    Cleans and splits each page's text into smaller chunks with metadata.

    Each returned chunk is a dictionary with:
    - "text":        The chunk's text content.
    - "page_number": The source page number (1-indexed).
    - "source":      The PDF file name.
    - "chunk_index": The chunk's position within its source page.

    Args:
        pages: A list of PageDocument objects from the ingestion step.

    Returns:
        A flat list of chunk dictionaries ready for embedding.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )

    all_chunks = []

    for page in pages:
        # Images don't need further chunking as they are already single items with captions
        if page.type in ("image", "table"):
            all_chunks.append({
                "text": page.text,
                "page_number": page.page_number,
                "source": page.source,
                "chunk_index": 0,
                "type": page.type,
                "image_path": getattr(page, "image_path", None),
            })
            continue

        cleaned = clean_text(page.text)
        if not cleaned:
            continue

        splits = splitter.split_text(cleaned)

        for i, split_text in enumerate(splits):
            chunk = {
                "text": split_text,
                "page_number": page.page_number,
                "source": page.source,
                "chunk_index": i,
                "type": "text",
                "image_path": None,
                "section_hint": getattr(page, "section_hint", None),
            }
            all_chunks.append(chunk)

    print(f"Created {len(all_chunks)} chunks from {len(pages)} pages.")
    return all_chunks


if __name__ == "__main__":
    # Quick smoke-test: run this file directly to inspect the first few chunks
    import os
    from dotenv import load_dotenv
    load_dotenv()

    from phase1.ingestion import extract_text_from_pdf

    pdf_path = os.path.join(os.path.dirname(__file__), "..", "ifc-annual-report-2024-financials.pdf")
    pages = extract_text_from_pdf(pdf_path)
    chunks = chunk_documents(pages)

    print("\n--- Sample: First 3 Chunks ---")
    for chunk in chunks[:3]:
        print(f"[Page {chunk['page_number']}, Chunk {chunk['chunk_index']}]")
        print(chunk["text"][:300])
        print("---")
