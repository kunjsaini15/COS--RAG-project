# server/main.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()


# ----------------------------- Health ---------------------------------
@app.get("/health")
def health():
    try:
        from server.deps import collection
        return {"ok": True, "count": collection.count()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ----------------------------- Schemas --------------------------------
class AskReq(BaseModel):
    question: str
    doc_id: Optional[str] = None
    top_k: int = 10  # we'll fetch a bigger internal candidate set


class AskResp(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]


# ----------------------- Query expansion (LLM) ------------------------
def expand_queries(client, q: str) -> List[str]:
    """Let the LLM produce a few short search variants."""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"Rewrite this into 3 short search queries:\n{q}"}],
            temperature=0.2,
        )
        lines = [l.strip("-•* ").strip() for l in resp.choices[0].message.content.splitlines()]
        variants = [q] + [s for s in lines if s]
        # dedupe while preserving order
        seen, out = set(), []
        for s in variants:
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out[:4]
    except Exception:
        return [q]


# ----------------------------- BM25 -----------------------------------
@dataclass
class _BM25Index:
    docs: List[str]
    ids: List[str]
    metas: List[Dict[str, Any]]
    engine: Any  # rank_bm25.BM25Okapi or None


def _tokenize(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def _build_bm25_index(collection, where=None) -> _BM25Index:
    """Safe BM25 builder that returns a stub index when there are 0 docs."""
    try:
        from rank_bm25 import BM25Okapi
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rank-bm25 not installed: {e}. Run 'pip install rank-bm25'.")

    res = collection.get(where=where)  # may be empty for tight filters
    ids = res.get("ids", []) or []
    docs = res.get("documents", []) or []
    metas = res.get("metadatas", []) or []

    if len(docs) == 0:
        return _BM25Index(docs=[], ids=[], metas=[], engine=None)

    toks = [_tokenize(d) for d in docs]
    engine = BM25Okapi(toks)
    return _BM25Index(docs=docs, ids=ids, metas=metas, engine=engine)


def _bm25_query(index: _BM25Index, q: str, top_k: int) -> List[Tuple[str, str, Dict[str, Any], float]]:
    """No-op if the index is empty."""
    if index is None or index.engine is None or not index.docs:
        return []
    toks = _tokenize(q)
    scores = index.engine.get_scores(toks)
    idxs = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
    return [(index.ids[i], index.docs[i], index.metas[i], float(scores[i])) for i in idxs]


# ------------------------------ RRF -----------------------------------
def rrf_fuse(
    dense: List[Tuple[str, str, Dict[str, Any], Optional[float]]],
    bm25: List[Tuple[str, str, Dict[str, Any], float]],
    k: int = 60,
    keep: int = 12,
) -> List[Tuple[str, str, Dict[str, Any], float, Optional[float], Optional[float]]]:
    """
    dense: (id, doc, meta, dense_distance)  # lower is better
    bm25 : (id, doc, meta, bm25_score)      # higher is better
    return: (id, doc, meta, rrf_score, dense_distance, bm25_score)
    """
    # Dense ranks: ascending by distance (None = worst)
    d_order = sorted(range(len(dense)), key=lambda i: (dense[i][3] if dense[i][3] is not None else 1e9))
    # BM25 ranks: descending by score
    b_order = sorted(range(len(bm25)), key=lambda i: bm25[i][3], reverse=True)

    d_rank = {dense[i][0]: r for r, i in enumerate(d_order, 1)}
    b_rank = {bm25[i][0]: r for r, i in enumerate(b_order, 1)}

    # Union of IDs across both lists
    ids = list({*(x[0] for x in dense), *(x[0] for x in bm25)})

    fused = []
    for id_ in ids:
        ref = next((x for x in dense if x[0] == id_), None) or next((x for x in bm25 if x[0] == id_), None)
        dense_dist = next((x[3] for x in dense if x[0] == id_), None)
        bm25_score = next((x[3] for x in bm25 if x[0] == id_), None)
        score = 0.0
        if id_ in d_rank:
            score += 1.0 / (k + d_rank[id_])
        if id_ in b_rank:
            score += 1.0 / (k + b_rank[id_])
        fused.append((id_, ref[1], ref[2], score, dense_dist, bm25_score))

    fused.sort(key=lambda x: x[3], reverse=True)
    return fused[:keep]


# ------------------------------ /ask ----------------------------------
@app.post("/ask", response_model=AskResp)
def ask(req: AskReq):
    from server.deps import collection, client

    # --------- Build a valid Chroma 'where' (0, 1, or many clauses) ---------
    clauses: List[Dict[str, Any]] = []
    if req.doc_id:
        clauses.append({"doc_id": req.doc_id})

    # Parse "semester 3"/"semester iii"
    m = re.search(r"\bsemester\s+([ivxlcdm]+|\d+)\b", req.question, re.I)
    if m:
        clauses.append({"semester": m.group(1).upper()})

    # Branch / program hints (adjust these to match your metadata)
    if re.search(r"\bapplied\s+mechanics\b", req.question, re.I):
        clauses.append({"branch": "APPLIED MECHANICS"})
    if re.search(r"\bb\.?\s*tech\b", req.question, re.I):
        clauses.append({"program": "BTECH"})

    if len(clauses) == 0:
        where = None
    elif len(clauses) == 1:
        where = clauses[0]               # single dict (no $and)
    else:
        where = {"$and": clauses}        # combine with $and

    # --------- BM25 index (subset if we have a filter; fallback to global) ---------
    if where is None:
        # cache a global BM25 over the whole collection
        if not hasattr(app.state, "bm25_index") or app.state.bm25_index is None:
            app.state.bm25_index = _build_bm25_index(collection, where=None)
        bm25_index = app.state.bm25_index
    else:
        # try a filtered BM25 first
        filtered_index = _build_bm25_index(collection, where=where)
        if filtered_index.engine is not None and filtered_index.docs:
            bm25_index = filtered_index
        else:
            # fallback to global if the subset is empty
            if not hasattr(app.state, "bm25_index") or app.state.bm25_index is None:
                app.state.bm25_index = _build_bm25_index(collection, where=None)
            bm25_index = app.state.bm25_index

    # --------- Multi-query dense retrieval with robust fallbacks ---------
    dense_cands: List[Tuple[str, str, Dict[str, Any], Optional[float]]] = []
    queries = expand_queries(client, req.question)
    dense_n = min(max(req.top_k, 10), 25)

    def _try_dense(q: str, w: Optional[Dict[str, Any]]):
        """Run a dense query; if filter shape causes errors, simplify and retry."""
        try:
            return collection.query(query_texts=[q], n_results=dense_n, where=w)
        except Exception as e:
            msg = str(e)
            # If the filter shape is the cause, try simplifying it
            if "$and" in msg or "Expected where" in msg:
                if isinstance(w, dict) and "$and" in w and len(w.get("$and", [])) == 1:
                    return collection.query(query_texts=[q], n_results=dense_n, where=w["$and"][0])
                # last resort: drop the filter
                return collection.query(query_texts=[q], n_results=dense_n, where=None)
            raise

    # primary pass with 'where'
    for q in queries:
        res = _try_dense(q, where)
        ids   = res.get("ids", [[]])[0]
        docs  = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0] if "distances" in res else [None] * len(ids)
        dense_cands.extend(zip(ids, docs, metas, dists))

    # if still empty and we had a filter, do a global pass
    if not dense_cands and where is not None:
        for q in queries:
            res = collection.query(query_texts=[q], n_results=dense_n, where=None)
            ids   = res.get("ids", [[]])[0]
            docs  = res.get("documents", [[]])[0]
            metas = res.get("metadatas", [[]])[0]
            dists = res.get("distances", [[]])[0] if "distances" in res else [None] * len(ids)
            dense_cands.extend(zip(ids, docs, metas, dists))

    # --------- BM25 retrieval (scoped or global index) ---------
    bm25_top = min(max(req.top_k, 10), 50)
    bm25_cands = _bm25_query(bm25_index, req.question, top_k=bm25_top)

    if not dense_cands and not bm25_cands:
        return {"answer": "I don't know.", "sources": []}

    # --------- RRF fusion ---------
    keep = max(1, min(req.top_k, 12))
    fused = rrf_fuse(dense_cands, bm25_cands, keep=keep)

    ids   = [x[0] for x in fused]
    docs  = [x[1] for x in fused]
    metas = [x[2] for x in fused]
    rrfs  = [x[3] for x in fused]
    dists = [x[4] for x in fused]
    bms   = [x[5] for x in fused]

    # Confidence gate (cosine distance: 0 is best)
    LOW_CONF = all((d is None or d > 0.40) for d in dists[:3])

    # Build context with citations and scores
    blocks = []
    for i, (txt, meta, dist, bm, rrf) in enumerate(zip(docs, metas, dists, bms, rrfs), start=1):
        tag = f"[{i}] (doc_id={meta.get('doc_id')}, page={meta.get('page')}, dist={dist if dist is not None else 'na'}, bm25={bm if bm is not None else 'na'}, rrf={rrf:.3f})"
        blocks.append(f"{tag}\n{txt}")
    context = "\n\n".join(blocks)

    prompt = f"""You are a precise campus assistant.

INSTRUCTIONS:
- Use ONLY the CONTEXT below. Synthesize across snippets if needed.
- Add bracketed citations like [2], [5] after claims.
- If the answer is not in the context, reply exactly: "I don't know."

CONTEXT:
{context}

QUESTION: {req.question}
FINAL ANSWER (concise, with [#] citations):"""

    try:
        answer = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1 if not LOW_CONF else 0.2,
        ).choices[0].message.content
    except Exception:
        answer = "I couldn't reach the answer model. Here are the most relevant excerpts."

    # include distances/bm25/rrf in sources for transparency
    sources = []
    for i in range(len(docs)):
        src = {
            "id": ids[i],
            "doc_id": metas[i].get("doc_id"),
            "title": metas[i].get("title"),
            "page": metas[i].get("page"),
            "distance": dists[i],
            "bm25": bms[i],
            "rrf": rrfs[i],
        }
        sources.append(src)

    return {"answer": answer, "sources": sources}


# ------------------------- Utility: refresh BM25 -----------------------
@app.post("/refresh-bm25")
def refresh_bm25():
    """Rebuild BM25 index after big re-ingests (optional)."""
    try:
        from server.deps import collection
        app.state.bm25_index = _build_bm25_index(collection, where=None)
        return {"ok": True, "docs_indexed": len(app.state.bm25_index.docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
