# server/rag/chunkers.py
from __future__ import annotations
import re
from typing import Iterable, Iterator, Dict, Any
import fitz  # PyMuPDF

# sentence / paragraph splitters
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')
_PARA_SPLIT = re.compile(r'\r?\n\r?\n+')

def _yield_wrapped(text: str, max_chars: int) -> Iterable[str]:
    """Yield <= max_chars pieces from a paragraph, preferring sentence boundaries."""
    text = text.strip()
    if not text:
        return
    if len(text) <= max_chars:
        yield text
        return

    parts = _SENT_SPLIT.split(text)
    buf = ""
    for s in parts:
        s = s.strip()
        if not s:
            continue
        if buf and len(buf) + 1 + len(s) > max_chars:
            yield buf
            buf = s
        else:
            buf = s if not buf else f"{buf} {s}"
    if buf:
        yield buf

def chunk_pdf(
    pdf_path: str,
    title: str,
    doc_id: str,
    *,
    max_chars: int = 1800,   # longer chunks help RAG
    overlap: int = 350,      # keep some context between chunks
) -> Iterator[Dict[str, Any]]:
    """
    Stream chunks shaped for Chroma:
    {
      "id": "<doc_id>-<page>-<n>",
      "document": "<chunk text>",
      "metadata": {"doc_id": ..., "title": ..., "page": <int>, "chunk_id": "<same as id>"},
      "text": "<chunk text>"  # alias for older ingest scripts
    }
    """
    with fitz.open(pdf_path) as doc:
        buf = ""
        last_page = 1
        chunk_no = 0

        for page_idx, page in enumerate(doc, start=1):
            last_page = page_idx

            # Block-level extraction keeps reading order far better than raw "text"
            blocks = page.get_text("blocks") or []  # each block: (x0,y0,x1,y1, text, ...)
            blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))  # top-to-bottom, left-to-right
            page_text = "\n\n".join((b[4] or "").strip() for b in blocks if (b[4] or "").strip())

            # Split into paras, then wrap to max_chars
            for para in _PARA_SPLIT.split(page_text):
                para = para.strip()
                if not para:
                    continue
                for piece in _yield_wrapped(para, max_chars=max_chars):
                    if not piece:
                        continue

                    if buf and len(buf) + 1 + len(piece) > max_chars:
                        # flush buffer
                        chunk_no += 1
                        cid = f"{doc_id}-{page_idx}-{chunk_no}"
                        text = buf.strip()
                        meta = {"doc_id": doc_id, "title": title, "page": page_idx, "chunk_id": cid}
                        yield {"id": cid, "document": text, "metadata": meta, "text": text}

                        # keep overlap tail + new piece
                        tail = buf[-overlap:] if overlap > 0 else ""
                        buf = (tail + " " + piece).strip()
                    else:
                        buf = piece if not buf else f"{buf}\n{piece}"

        if buf.strip():
            chunk_no += 1
            cid = f"{doc_id}-{last_page}-{chunk_no}"
            text = buf.strip()
            meta = {"doc_id": doc_id, "title": title, "page": last_page, "chunk_id": cid}
            yield {"id": cid, "document": text, "metadata": meta, "text": text}
