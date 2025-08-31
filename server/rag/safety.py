import re

_PHONE = re.compile(r"\b(?:\+?91[- ]?)?[6-9]\d{9}\b")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_AADHAAR = re.compile(r"\b\d{4} \d{4} \d{4}\b")

HINGLISH_MAP = {
    "kitna": "how much",
    "kya": "what",
    "kab": "when",
    "kaise": "how",
    "kahan": "where",
    "batao": "tell",
    "chutti": "leave",
}

_WS = re.compile(r"\s+")

def normalize_hinglish(q: str) -> str:
    q = q.lower()
    q = _WS.sub(" ", q).strip()
    for k,v in HINGLISH_MAP.items():
        q = re.sub(fr"\b{k}\b", v, q)
    return q

def redact_pii(text: str) -> str:
    for pat in (_PHONE, _EMAIL, _AADHAAR):
        text = pat.sub("[REDACTED]", text)
    return text