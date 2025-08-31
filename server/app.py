from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
from .deps import client, LLM_MODEL
from .rag.retriever import search
from .rag.prompts import SYSTEM, USER_TEMPLATE, format_context
from .rag.safety import redact_pii

app = FastAPI(title="Campus COS Assistant")

class ChatRequest(BaseModel):
    message: str
    top_k: int | None = 12

class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    latency_ms: int

import time

@app.post("/chat")
def chat(req: ChatRequest) -> ChatResponse:
    t0 = time.time()
    hits = search(req.message, k=req.top_k or 12)
    ctx = format_context(hits[:8])

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(q=req.message, ctx=ctx)}
    ]
    resp = client.chat.completions.create(model=LLM_MODEL, messages=messages, temperature=0)
    answer = resp.choices[0].message.content.strip()
    answer = redact_pii(answer)

    elapsed = int((time.time() - t0) * 1000)
    citations = [h["metadata"] for h in hits[:4]]

    return ChatResponse(answer=answer, citations=citations, latency_ms=elapsed)