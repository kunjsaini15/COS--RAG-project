# server/rag/table_extractor.py
from __future__ import annotations
import pdfplumber
from typing import Iterator, Dict, Any

def extract_semester_table_rows(pdf_path: str, title: str, doc_id: str) -> Iterator[Dict[str, Any]]:
    """
    Yields normalized 'row' facts like:
      document: "Semester III: MLL100 …; APL106 …; APL101 …; …"
      metadata: { doc_id, title, page, semester: "III", kind: "table" }
    """
    with pdfplumber.open(pdf_path) as pdf:
        for page_i, page in enumerate(pdf.pages, start=1):
            try:
                tables = page.extract_tables()
            except Exception:
                tables = []
            for tbl in tables:
                # normalize rows (strip empties)
                norm = [[(c or "").strip() for c in row] for row in tbl if any((c or "").strip() for c in row)]
                if not norm:
                    continue

                header = " ".join(norm[0]).lower()
                # Heuristic: our curriculum grid has "semester" and many "course" columns
                if "semester" in header and "course" in header:
                    for row in norm[1:]:
                        sem = (row[0] or "").upper().replace("SEMESTER", "").strip()
                        if not sem:
                            continue
                        # collect non-empty course cells; skip trailing totals/credits cells if present
                        cells = [c for c in row[1:] if c and c != "0"]
                        if not cells:
                            continue
                        # join cells into a clean sentence
                        text = "Semester " + sem + ": " + "; ".join(cells)
                        cid = f"{doc_id}-sem-{sem}"
                        meta = {
                            "doc_id": doc_id,
                            "title": title,
                            "page": page_i,
                            "semester": sem,   # <— critical for precise filtering
                            "kind": "table",
                        }
                        yield {"id": cid, "document": text, "metadata": meta, "text": text}
