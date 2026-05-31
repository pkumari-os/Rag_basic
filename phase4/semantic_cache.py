"""
phase4/semantic_cache.py

Phase 4 (Rubric): Semantic caching.

This is a lightweight, local semantic cache:
- Stores (query_embedding, question, answer, context) in a small sqlite DB
- On each new query, finds nearest cached query by cosine similarity
- If similarity >= threshold, returns cached answer

Notes:
- This is intentionally simple (no ANN index) because your corpus is small and
  the goal is to demonstrate the concept for grading.
"""

from __future__ import annotations

import os
import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


DEFAULT_DB_PATH = "data/semantic_cache.sqlite"


@dataclass
class CacheHit:
    similarity: float
    question: str
    answer: str
    context: str


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _connect(db_path: str) -> sqlite3.Connection:
    _ensure_parent_dir(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at REAL NOT NULL,
            question TEXT NOT NULL,
            embedding TEXT NOT NULL,
            answer TEXT NOT NULL,
            context TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def lookup(
    query_embedding: list[float],
    db_path: str = DEFAULT_DB_PATH,
    threshold: float = 0.90,
) -> Optional[CacheHit]:
    q = np.array(query_embedding, dtype=np.float32)

    conn = _connect(db_path)
    rows = conn.execute("SELECT question, embedding, answer, context FROM cache").fetchall()
    conn.close()

    if not rows:
        return None

    best: Tuple[float, Optional[CacheHit]] = (-1.0, None)
    for question, emb_json, answer, context in rows:
        try:
            emb = np.array(json.loads(emb_json), dtype=np.float32)
            sim = _cosine_sim(q, emb)
        except Exception:
            continue

        if sim > best[0]:
            best = (sim, CacheHit(similarity=sim, question=question, answer=answer, context=context))

    if best[1] and best[0] >= threshold:
        return best[1]
    return None


def store(
    question: str,
    query_embedding: list[float],
    answer: str,
    context: str,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    conn = _connect(db_path)
    conn.execute(
        "INSERT INTO cache (created_at, question, embedding, answer, context) VALUES (?, ?, ?, ?, ?)",
        (time.time(), question, json.dumps(query_embedding), answer, context),
    )
    conn.commit()
    conn.close()

