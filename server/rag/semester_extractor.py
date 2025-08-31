# server/rag/semester_extractor.py
from __future__ import annotations
from typing import Iterator, Dict, Any, List
import re
import fitz  # PyMuPDF

HEAD_RE = re.compile(r"^\s*semester\s*(?P<sem>(?:[ivxlcdm]+|\d+))\b", re.I)
CODE_RE = re.compile(r"\b[A-Z]{2,5}\s?\d{2,3}[A-Z]?\b")  # e.g., APL106, MLL100, XXX123A
AM_RE   = re.compile(r"\bapplied\s+mechanics\b", re.I)
BTECH_RE= re.compile(r"\bb\.?\s*tech\b", re.I)

def _normalize_sem(s: str) -> str:
    s = s.strip().upper()
    # allow either roman or arabic
    return s

def _collect_course_lines(lines: List[str]) -> List[str]:
    out = []
    for ln in lines:
        t = " ".join(ln.split())
        if CODE_RE.search(t):
            out.append(t)
    return out

def extract_semester_headings_rows(pdf_path: str, title: str, doc_id: str) -> Iterator[Dict[str, Any]]:
    """
    Find headings like 'Semester III' and emit one canonical sentence per heading:
      document: "Semester III (BTECH Applied Mechanics): APL106 ...; APL101 ...; ..."
      metadata: { doc_id, title, page, semester: 'III', program: 'BTECH', branch: 'APPLIED MECHANICS', kind: 'semester_heading' }
    """
    with fitz.open(pdf_path) as doc:
        for pidx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            lines = [ln for ln in text.splitlines() if ln.strip()]
            # detect program/branch hints on this page
            has_am    = bool(AM_RE.search(text))
            has_btech = bool(BTECH_RE.search(text))

            # find all lines that look like "Semester III"
            head_idxs = [i for i, ln in enumerate(lines) if HEAD_RE.search(ln)]
            for i in head_idxs:
                m = HEAD_RE.search(lines[i])
                sem = _normalize_sem(m.group("sem"))
                # collect following lines until next heading or a big gap
                tail = []
                for j in range(i+1, min(i+40, len(lines))):
                    if HEAD_RE.search(lines[j]):
                        break
                    tail.append(lines[j])

                courses = _collect_course_lines(tail)
                if not courses:
                    continue

                program = "BTECH" if has_btech else None
                branch  = "APPLIED MECHANICS" if has_am else None
                label   = f"Semester {sem}" + (f" ({program or ''} {branch or ''})".replace("  ", " ").strip() if (program or branch) else "")

                txt = f"{label}: " + "; ".join(courses)
                cid = f"{doc_id}-sem-{sem}-p{pidx}"

                meta = {
                    "doc_id": doc_id,
                    "title": title,
                    "page": pidx,
                    "semester": sem,
                    "program": program,
                    "branch": branch,
                    "kind": "semester_heading",
                }
                yield {"id": cid, "document": txt, "metadata": meta, "text": txt}
