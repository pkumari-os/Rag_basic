import json
import os
import sys

import fitz
from dotenv import load_dotenv
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from phase1.config import GENERATION_MODEL, IMAGES_DIR, PDF_PATH
from phase1.embedder import get_genai_client
from phase1.table_extraction import extract_tables_from_pdf

SUMMARIES_PATH = "data/multimodal_summaries.json"


def extract_and_summarize():
    load_dotenv()

    os.makedirs(IMAGES_DIR, exist_ok=True)
    client = get_genai_client()

    # Also persist structured tables (text.txt data parsing)
    extract_tables_from_pdf(PDF_PATH)
    
    print(f"Opening PDF: {PDF_PATH}")
    doc = fitz.open(str(PDF_PATH))
    summaries = []
    
    # We'll process a subset of pages if it's too large, or just all table pages.
    # To keep it manageable for this demo, let's limit to the first 10 pages with tables.
    max_images = 10
    count = 0
    
    for page_index in range(len(doc)):
        if count >= max_images:
            break
            
        page = doc[page_index]
        
        # Use PyMuPDF's table detection
        tables = page.find_tables()
        
        # Also check for images/drawings which might be charts
        has_drawings = len(page.get_drawings()) > 10
        
        if tables.tables or has_drawings:
            print(f"[{count+1}/{max_images}] Processing Page {page_index + 1} (Tables: {len(tables.tables)}, Drawings: {len(page.get_drawings())})")
            
            # Render page to image
            # Matrix(2,2) = 2x zoom for better OCR/Vision quality
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) 
            img_path = os.path.join(str(IMAGES_DIR), f"page_{page_index + 1}.png")
            pix.save(img_path)
            
            # Summarize with Gemini
            # We pass the image as a PIL object or bytes
            img = Image.open(img_path)
            
            prompt = """
            This is a page from the IFC Annual Report 2024. 
            Please provide a comprehensive summary of the financial data presented in this image.
            - If there are tables, list the main rows, columns, and key values.
            - If there are charts (bar, pie, line), describe the trends, categories, and percentages.
            - Include any specific financial metrics mentioned (e.g., Net Income, Commitments, Portfolio).
            
            Your summary will be used for a vector search index, so be descriptive and include key keywords.
            """
            
            try:
                response = client.models.generate_content(
                    model=GENERATION_MODEL,
                    contents=[prompt, img],
                )
                
                summary_text = response.text
                print(f"Summary generated for page {page_index + 1}.")
                
                summaries.append({
                    "page_number": page_index + 1,
                    "image_path": img_path,
                    "summary": summary_text,
                    "type": "image"
                })
                count += 1
                
            except Exception as e:
                print(f"Error processing page {page_index + 1}: {e}")
                
    with open(SUMMARIES_PATH, "w") as f:
        json.dump(summaries, f, indent=4)
    
    print(f"\nMultimodal ingestion complete. Processed {len(summaries)} pages.")
    print(f"Summaries saved to: {SUMMARIES_PATH}")

if __name__ == "__main__":
    extract_and_summarize()
