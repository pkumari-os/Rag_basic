"""
phase6/patch_extractor.py

Splits a page image into a grid of patches for ColPali-like processing.

ColPali (and ColBERT/ColBERT-style late-interaction models) operate on
sub-image "patches" rather than full pages. This module implements the
visual preprocessing step: divide a page image into an N×M grid of
rectangular patches so that each patch can be embedded independently,
allowing more granular retrieval than a single page-level embedding.

Patch layout (default 2 rows × 3 cols):
  ┌──────┬──────┬──────┐
  │ r0c0 │ r0c1 │ r0c2 │
  ├──────┼──────┼──────┤
  │ r1c0 │ r1c1 │ r1c2 │
  └──────┴──────┴──────┘
"""

from __future__ import annotations

import os
from pathlib import Path
from PIL import Image


PATCH_ROWS = 2
PATCH_COLS = 3


def extract_patches(
    image_path: str,
    rows: int = PATCH_ROWS,
    cols: int = PATCH_COLS,
) -> list[dict]:
    """
    Splits a page image into a rows×cols grid of patches.

    Args:
        image_path: Path to the full-page PNG image.
        rows:       Number of horizontal divisions.
        cols:       Number of vertical divisions.

    Returns:
        A list of patch dicts, each containing:
        - "image":    PIL Image of the patch.
        - "row":      Row index (0-based, top-to-bottom).
        - "col":      Column index (0-based, left-to-right).
        - "patch_id": String identifier, e.g. "r0c1".
        - "bbox":     [left, top, right, bottom] in original pixel space.
        - "page_w":   Original image width.
        - "page_h":   Original image height.
    """
    img = Image.open(image_path)
    w, h = img.size
    patch_w = w // cols
    patch_h = h // rows

    patches = []
    for r in range(rows):
        for c in range(cols):
            left = c * patch_w
            top = r * patch_h
            right = min(left + patch_w, w)
            bottom = min(top + patch_h, h)
            patch_img = img.crop((left, top, right, bottom))
            patches.append(
                {
                    "image": patch_img,
                    "row": r,
                    "col": c,
                    "patch_id": f"r{r}c{c}",
                    "bbox": [left, top, right, bottom],
                    "page_w": w,
                    "page_h": h,
                }
            )
    return patches


def get_patch_thumbnails(
    image_path: str,
    contributing_patches: list[dict],
    max_patches: int = 2,
) -> list[dict]:
    """
    Crops the top matching patch regions as small thumbnails for attribution.

    Avoids drawing a full-page coloured grid over text (which obscures reading).
    Falls back to row/col grid positions when bbox is missing from stored metadata.
    """
    if not image_path or not os.path.exists(image_path):
        return []

    img = Image.open(image_path)
    w, h = img.size
    patch_w = w // PATCH_COLS
    patch_h = h // PATCH_ROWS

    thumbnails: list[dict] = []
    seen_ids: set[str] = set()

    for patch in contributing_patches[:max_patches]:
        pid = patch.get("patch_id", "")
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        bbox = patch.get("bbox")
        if bbox and len(bbox) == 4:
            left, top, right, bottom = bbox
        else:
            row = int(patch.get("row", 0))
            col = int(patch.get("col", 0))
            left = col * patch_w
            top = row * patch_h
            right = min(left + patch_w, w)
            bottom = min(top + patch_h, h)

        crop = img.crop((left, top, right, bottom))
        thumbnails.append(
            {
                "patch_id": pid,
                "score": patch.get("score"),
                "image": crop,
                "region": f"row {patch.get('row', '?')}, col {patch.get('col', '?')}",
            }
        )

    return thumbnails


def format_attribution_text(contributing_patches: list[dict]) -> str:
    """Plain-text attribution (no overlays on the page image)."""
    lines = []
    for p in contributing_patches:
        score = p.get("score")
        score_str = f" (score {score:.3f})" if score is not None else ""
        desc = (p.get("description") or "")[:200]
        lines.append(f"- **{p.get('patch_id', '?')}**{score_str}: {desc}")
    return "\n".join(lines) if lines else "_No patch details available._"
