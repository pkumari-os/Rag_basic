"""
Extract tables from the PDF with PyMuPDF and persist structured outputs.

Satisfies text.txt data-parsing requirement:
  "Save table data in a representative structured format (.md, .json, .csv)"
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz

from phase1.config import PDF_PATH, TABLES_DIR


def extract_tables_from_pdf(pdf_path: Path | None = None) -> list[dict]:
    """
    Extracts tables per page and writes:
      - data/tables/all_tables.json
      - data/tables/page_{n}.json (per page with tables)
      - data/tables/page_{n}.md   (markdown view)
    """
    pdf_path = pdf_path or PDF_PATH
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []

    with fitz.open(str(pdf_path)) as doc:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_num = page_index + 1
            finder = page.find_tables()
            if not finder.tables:
                continue

            page_tables = []
            for t_idx, table in enumerate(finder.tables):
                try:
                    rows = table.extract()
                except Exception:
                    continue
                if not rows:
                    continue

                page_tables.append(
                    {
                        "table_index": t_idx,
                        "rows": rows,
                        "row_count": len(rows),
                        "col_count": len(rows[0]) if rows else 0,
                    }
                )

            if not page_tables:
                continue

            record = {
                "page_number": page_num,
                "source": pdf_path.name,
                "tables": page_tables,
            }
            all_records.append(record)

            page_json = TABLES_DIR / f"page_{page_num}.json"
            with open(page_json, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)

            md_lines = [f"# Page {page_num} tables\n"]
            for tbl in page_tables:
                md_lines.append(f"## Table {tbl['table_index']}\n")
                for row in tbl["rows"]:
                    md_lines.append("| " + " | ".join(str(c) if c else "" for c in row) + " |")
                md_lines.append("")
            (TABLES_DIR / f"page_{page_num}.md").write_text("\n".join(md_lines), encoding="utf-8")

    summary_path = TABLES_DIR / "all_tables.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    print(f"Extracted tables from {len(all_records)} pages → {TABLES_DIR}")
    return all_records


def table_records_to_documents(records: list[dict]) -> list[dict]:
    """Convert table records to text blobs suitable for chunking/indexing."""
    docs = []
    for rec in records:
        parts = [f"[TABLE DATA — Page {rec['page_number']}]"]
        for tbl in rec["tables"]:
            parts.append(f"Table {tbl['table_index']}:")
            for row in tbl["rows"][:40]:  # cap rows per table for embedding size
                parts.append(" | ".join(str(c) if c else "" for c in row))
        docs.append(
            {
                "page_number": rec["page_number"],
                "source": rec["source"],
                "text": "\n".join(parts),
                "type": "table",
            }
        )
    return docs
