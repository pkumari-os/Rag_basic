"""
Shared configuration for reproducible runs across all phases.

Set these in `.env` (see `.env.example`):
  GOOGLE_CLOUD_PROJECT
  GOOGLE_CLOUD_LOCATION
  LANGFUSE_* (optional, set LANGFUSE_ENABLED=true when valid)
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai.types import HttpOptions

load_dotenv()

# Repo root (parent of phase1/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PDF_FILENAME = "ifc-annual-report-2024-financials.pdf"
PDF_PATH = PROJECT_ROOT / PDF_FILENAME

DATA_DIR = PROJECT_ROOT / "data"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
IMAGES_DIR = DATA_DIR / "images"
TABLES_DIR = DATA_DIR / "tables"
PHASE6_PATCHES_DIR = DATA_DIR / "phase6_patches"

GENERATION_MODEL = "gemini-2.0-flash"
EMBEDDING_MODEL = "text-embedding-005"

EMBED_BATCH_SIZE = 5
EMBED_RETRY_DELAY = 60
EMBED_MAX_RETRIES = 3


_PLACEHOLDER_PROJECTS = frozenset(
    {"", "your-gcp-project-id", "your-project-id", "changeme", "my-project"}
)


def _project_from_gcloud() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        project = (out.stdout or "").strip()
        if project and project not in _PLACEHOLDER_PROJECTS:
            return project
    except Exception:
        pass
    return None


def get_gcp_project() -> str:
    """
    Resolves the Vertex AI GCP project ID.

    Order: GOOGLE_CLOUD_PROJECT in .env → gcloud default project.
    """
    project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip()
    if project in _PLACEHOLDER_PROJECTS:
        project = ""

    if not project:
        project = _project_from_gcloud() or ""

    if not project or project in _PLACEHOLDER_PROJECTS:
        raise ValueError(
            "Invalid GOOGLE_CLOUD_PROJECT. Edit .env and set your real GCP project ID, e.g.\n"
            "  GOOGLE_CLOUD_PROJECT=gd-gcp-gridu-genai\n"
            "  GOOGLE_CLOUD_LOCATION=us-central1\n"
            "Then run: gcloud auth application-default login\n"
            "Enable Vertex AI API on that project in Google Cloud Console."
        )
    return project


def validate_gcp_config() -> tuple[str, str]:
    """Call at pipeline start; returns (project, location)."""
    project = get_gcp_project()
    location = (os.getenv("GOOGLE_CLOUD_LOCATION") or "us-central1").strip()
    return project, location


def langfuse_enabled() -> bool:
    on = os.getenv("LANGFUSE_ENABLED", "false").lower() in ("1", "true", "yes")
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    sk = os.getenv("LANGFUSE_SECRET_KEY", "")
    return on and pk.startswith("pk-lf-") and sk.startswith("sk-lf-")


def get_genai_client() -> genai.Client:
    """
    Google GenAI client via Vertex AI (no API keys in code).

    Requires: gcloud auth application-default login
              GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION in .env
    """
    project, location = validate_gcp_config()
    return genai.Client(
        vertexai=True,
        project=project,
        location=location,
        http_options=HttpOptions(api_version="v1"),
    )
