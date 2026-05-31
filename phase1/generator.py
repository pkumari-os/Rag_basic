"""
phase1/generator.py — Gemini 2.0 Flash generation with streaming + optional Langfuse.
"""

import os
from contextlib import nullcontext

from dotenv import load_dotenv
from google import genai
from google.genai.types import GenerateContentConfig

from phase1.config import GENERATION_MODEL, langfuse_enabled
from phase1.retriever import format_context

load_dotenv()

SYSTEM_INSTRUCTION = """You are a knowledgeable financial analyst assistant specializing in the \
IFC Annual Report 2024. Answer using ONLY the context provided.

- Do not invent numbers or facts.
- If context is insufficient, say so clearly.
- Cite page numbers when stating figures.
- Be concise and professional."""


def _langfuse_generation_span(query: str, context_text: str):
    """Optional Langfuse span around generation (text.txt observability)."""
    if not langfuse_enabled():
        return nullcontext()
    try:
        from langfuse import Langfuse

        client = Langfuse()
        return client.start_as_current_observation(
            name="rag_generation",
            input={"query": query, "context_preview": context_text[:1500]},
        )
    except Exception:
        return nullcontext()


def generate_answer_streaming(query: str, context, genai_client: genai.Client):
    """Stream answer tokens. `context` may be a str or list of retrieved chunk dicts."""
    images = []
    if isinstance(context, list):
        context_text = format_context(context)
        for res in context:
            if res.get("type") == "image" and res.get("image_path"):
                path = res["image_path"]
                if os.path.exists(path):
                    from PIL import Image

                    images.append(Image.open(path))
    else:
        context_text = context

    user_message = f"""Context from IFC Annual Report:
{context_text}

User Question: {query}

Answer based on the context and any images provided."""

    contents = images + [user_message]

    with _langfuse_generation_span(query, context_text):
        try:
            stream = genai_client.models.generate_content_stream(
                model=GENERATION_MODEL,
                contents=contents,
                config=GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                    max_output_tokens=1024,
                ),
            )
            for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            yield f"Error during generation: {e}"


def generate_answer(query: str, context, genai_client: genai.Client) -> str:
    return "".join(generate_answer_streaming(query, context, genai_client))
