"""
phase6/run_ingestion.py

Phase 6 one-time ingestion: builds the ColPali-like patch embedding index.

What this script does
---------------------
1. Scans data/images/ for page images produced by Phase 1 ingestion.
2. For each page image, splits it into a 2×3 grid of patches
   (phase6/patch_extractor.py).
3. Sends each patch to Gemini Multimodal to get a textual description.
4. Embeds each description using Google's text-embedding-005 model.
5. Stores all patch vectors + metadata in a Qdrant collection
   (phase6/colpali_store.py).
6. Saves the index to disk (data/phase6_patches/) so Qdrant in-memory
   instances can be rebuilt on app restart without re-calling Gemini.

Usage
-----
    python phase6/run_ingestion.py [--max-pages N]

Options
-------
  --max-pages N   Process at most N page images (default: 60).
                  Set to 0 to process all pages.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from PIL import Image
from google import genai
from google.genai.types import GenerateContentConfig, Part

from phase1.config import GENERATION_MODEL, IMAGES_DIR
from phase1.embedder import get_genai_client, embed_texts
from phase6.patch_extractor import extract_patches
from phase6.colpali_store import (
    get_qdrant_client,
    build_patch_collection,
    save_patch_index,
)

IMAGE_DIR = IMAGES_DIR
PATCH_ROWS = 2
PATCH_COLS = 3
BATCH_SIZE = 5
RETRY_DELAY = 60


def describe_patch(
    patch_img: Image.Image,
    genai_client: genai.Client,
    page_num: int,
    patch_id: str,
) -> str:
    """
    Sends a single patch image to Gemini and returns a detailed text description.

    The description becomes the "text" that is embedded and stored in Qdrant,
    bridging the multimodal gap between visual patches and text embeddings.
    """
    buf = io.BytesIO()
    patch_img.save(buf, format="PNG")
    image_data = buf.getvalue()

    prompt = (
        f"This is patch {patch_id} (row/col grid) from page {page_num} of the "
        "IFC Annual Report 2024. "
        "Describe the content in 2–4 specific sentences focusing on: "
        "any numbers, labels, axes, chart types, table headers/values, "
        "financial metrics, and textual data visible in this region. "
        "Be precise and keyword-rich — this description will be used for semantic search."
    )

    for attempt in range(1, 4):
        try:
            response = genai_client.models.generate_content(
                model=GENERATION_MODEL,
                contents=[
                    Part.from_bytes(data=image_data, mime_type="image/png"),
                    prompt,
                ],
                config=GenerateContentConfig(temperature=0.0),
            )
            return response.text.strip()
        except Exception as exc:
            if "429" in str(exc) and attempt < 3:
                print(f"    Rate limit; waiting {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                return f"[Description unavailable: {exc}]"

    return "[Description unavailable: retries exhausted]"


def collect_page_images(image_dir: Path, max_pages: int) -> dict[int, str]:
    """
    Builds a {page_number: image_path} mapping from image_dir.

    Prefers *_visual.png files (annotated renders) over plain page_N.png.
    """
    page_images: dict[int, str] = {}

    for img_path in sorted(image_dir.glob("*.png")):
        stem = img_path.stem  # e.g. "page_4_visual" or "page_4"
        parts = stem.split("_")
        try:
            page_num = int(parts[1])
        except (IndexError, ValueError):
            continue

        # Prefer _visual renders
        if "_visual" in stem or page_num not in page_images:
            page_images[page_num] = str(img_path)

    pages = sorted(page_images.items())
    if max_pages and max_pages > 0:
        pages = pages[:max_pages]
    return dict(pages)


def run_phase6_ingestion(max_pages: int = 60) -> None:
    print("=" * 60)
    print("  Phase 6 — ColPali-like Patch Ingestion")
    print("=" * 60)

    if not IMAGE_DIR.exists():
        print(
            f"ERROR: {IMAGE_DIR} not found. "
            "Please run `python phase1/run_ingestion.py` first to generate page images."
        )
        return

    genai_client = get_genai_client()
    page_images = collect_page_images(IMAGE_DIR, max_pages)
    total_pages = len(page_images)
    print(f"Found {total_pages} page images to process (max_pages={max_pages or 'all'}).")

    patch_records: list[dict] = []

    for i, (page_num, img_path) in enumerate(page_images.items(), start=1):
        print(f"[{i}/{total_pages}] Page {page_num}: {img_path}")
        patches = extract_patches(img_path, rows=PATCH_ROWS, cols=PATCH_COLS)

        for patch_info in patches:
            pid = patch_info["patch_id"]
            description = describe_patch(
                patch_info["image"], genai_client, page_num, pid
            )
            print(f"    {pid}: {description[:80]}...")

            patch_records.append(
                {
                    "page_number": page_num,
                    "patch_id": pid,
                    "row": patch_info["row"],
                    "col": patch_info["col"],
                    "bbox": patch_info["bbox"],
                    "image_path": img_path,
                    "description": description,
                    "source": "ifc-annual-report-2024-financials.pdf",
                }
            )

    total_patches = len(patch_records)
    print(f"\nGenerated {total_patches} patch descriptions. Embedding now...")

    # Embed in batches
    descriptions = [r["description"] for r in patch_records]
    all_embeddings: list[list[float]] = []

    for start in range(0, total_patches, BATCH_SIZE):
        batch = descriptions[start : start + BATCH_SIZE]
        vecs = embed_texts(batch, genai_client)
        all_embeddings.extend(vecs)
        done = min(start + BATCH_SIZE, total_patches)
        print(f"  Embedded {done}/{total_patches}")

    for record, emb in zip(patch_records, all_embeddings):
        record["embedding"] = emb

    # Persist to disk
    print("\nSaving index to disk...")
    save_patch_index(patch_records)

    # Build Qdrant collection (in-memory or persistent)
    embedding_dim = len(all_embeddings[0])
    qdrant_client = get_qdrant_client()
    build_patch_collection(qdrant_client, patch_records, embedding_dim)

    print("\n" + "=" * 60)
    print(f"  Phase 6 ingestion complete!")
    print(f"  Pages processed : {total_pages}")
    print(f"  Patches indexed : {total_patches}")
    print(f"  Embedding dim   : {embedding_dim}")
    print(f"  Index saved to  : data/phase6_patches/")
    print("=" * 60)
    print("\nYou can now use Phase 6 in the Streamlit app.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 6 ColPali ingestion")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=60,
        help="Max number of page images to process (0 = all)",
    )
    args = parser.parse_args()
    run_phase6_ingestion(max_pages=args.max_pages)
