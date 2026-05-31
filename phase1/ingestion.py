import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import fitz  # PyMuPDF
from google import genai
from google.genai.types import GenerateContentConfig, Part

from phase1.config import GENERATION_MODEL, IMAGES_DIR


@dataclass
class PageDocument:
    """Extracted page unit with metadata (text.txt: collect all possible metadata)."""
    page_number: int
    source: str
    text: str
    type: str = "text"  # text | image | table
    image_path: Optional[str] = None
    section_hint: Optional[str] = None  # optional structure hint from first heading line


def _section_hint_from_text(raw_text: str) -> Optional[str]:
    """Use first non-empty line as a coarse section label when available."""
    for line in raw_text.splitlines():
        line = line.strip()
        if len(line) > 3:
            return line[:120]
    return None


def describe_page_visuals(
    page, page_num: int, output_dir: str, genai_client: genai.Client
) -> Optional[Tuple[str, str]]:
    """Renders a page to an image and uses Gemini to describe its visual components."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Render page to high-res image (2x zoom for clarity)
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img_path = os.path.join(output_dir, f"page_{page_num}_visual.png")
    pix.save(img_path)

    try:
        with open(img_path, "rb") as f:
            image_data = f.read()

        prompt = """Analyze this page from the IFC Annual Report. 
        1. Identify any Charts, Graphs, or Figures (e.g., 'Figure 6').
        2. Identify any complex Tables.
        3. Describe the data in these visual elements in extreme detail (exact numbers, axes, labels, and trends).
        Focus specifically on data that is NOT easily readable as plain text.
        If there are no charts or tables, say 'NO_VISUAL_DATA'."""

        response = genai_client.models.generate_content(
            model=GENERATION_MODEL,
            contents=[
                Part.from_bytes(data=image_data, mime_type="image/png"),
                prompt
            ],
            config=GenerateContentConfig(temperature=0.0)
        )
        
        caption = response.text
        if "NO_VISUAL_DATA" in caption:
            # Cleanup if no useful visual data
            if os.path.exists(img_path):
                os.remove(img_path)
            return None
            
        return caption, img_path
    except Exception as e:
        print(f"Error describing visuals on page {page_num}: {e}")
        return None

def extract_content_multimodal(pdf_path: str, genai_client: genai.Client) -> List[PageDocument]:
    """Extracts text and comprehensive visual descriptions from a PDF."""
    pdf_file = Path(pdf_path)
    source_name = pdf_file.name
    output_images_dir = str(IMAGES_DIR)
    os.makedirs(output_images_dir, exist_ok=True)
    
    documents = []

    with fitz.open(str(pdf_file)) as pdf:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            page_num = page_index + 1
            print(f"📄 Processing Page {page_num}...")
            
            # 1. Extract Text
            raw_text = page.get_text()
            if raw_text.strip():
                documents.append(
                    PageDocument(
                        page_number=page_num,
                        source=source_name,
                        text=raw_text,
                        type="text",
                        section_hint=_section_hint_from_text(raw_text),
                    )
                )

            # 2. Extract and Describe Visuals (Charts/Tables)
            visual_data = describe_page_visuals(page, page_num, output_images_dir, genai_client)
            if visual_data:
                caption, img_path = visual_data
                print(f"   📊 Visual data found on page {page_num}")
                documents.append(PageDocument(
                    page_number=page_num,
                    source=source_name,
                    text=f"[VISUAL DATA DESCRIPTION]: {caption}",
                    type="image",
                    image_path=img_path
                ))

    return documents


def extract_text_from_pdf(pdf_path: str) -> List[PageDocument]:
    """
    Text-only extractor used by some Phase 1 utilities.

    Note: The main pipeline uses `extract_content_multimodal()` so images/tables
    can be captioned and indexed as well.
    """
    pdf_file = Path(pdf_path)
    source_name = pdf_file.name
    documents: List[PageDocument] = []

    with fitz.open(str(pdf_file)) as pdf:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            page_num = page_index + 1
            raw_text = page.get_text()
            if raw_text.strip():
                documents.append(
                    PageDocument(
                        page_number=page_num,
                        source=source_name,
                        text=raw_text,
                        type="text",
                    )
                )
    return documents
