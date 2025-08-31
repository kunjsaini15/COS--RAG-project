# server/rag/hybrid.py
from __future__ import annotations
from typing import List, Tuple, Dict, Any
from rank_bm25 import BM25Okapi
import re

Token = List[str]
def _tokenize(s: str) -> Token:
    return re.findall(r"[a-z0-9]+", s.lower())

class BM25Index:
    def __init__(self, docs: List[str], ids: List[str], metas: List[Dict[str, Any]]):
        self.docs = docs
        self.ids = ids
        self.metas = metas
        self.toks = [_tokenize(d) for d in docs]
        self.engine = BM25Okapi(self.toks)

    def query(self, q: str, top_k: int = 20):
        toks = _tokenize(q)
        scores = self.engine.get_scores(toks)
        # top_k by score
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.ids[i], self.docs[i], self.metas[i], float(scores[i])) for i in idxs]

def build_bm25_for_collection(collection, where=None) -> BM25Index:
    # pull everything (for your size it's fine)
    res = collection.get(where=where)  # returns dict with ids, documents, metadatas
    ids = res.get("ids", [])
    docs = res.get("documents", [])
    metas = res.get("metadatas", [])
    return BM25Index(docs, ids, metas)

def rrf_fuse(dense: List[Tuple[str,str,Dict[str,Any],float]],
             bm25:  List[Tuple[str,str,Dict[str,Any],float]],
             k: int = 60, keep: int = 12):
    """
    dense: list of (id, doc, meta, distance)  — lower is better
    bm25:  list of (id, doc, meta, score)     — higher is better
    RRF score = sum(1 / (k + rank))
    """
    # ranks
    d_order = sorted(range(len(dense)), key=lambda i: (dense[i][3] if dense[i][3] is not None else 1e9))
    b_order = sorted(range(len(bm25)),  key=lambda i: bm25[i][3], reverse=True)

    d_rank = {dense[i][0]: r for r, i in enumerate(d_order, 1)}
    b_rank = {bm25[i][0]:  r for r, i in enumerate(b_order, 1)}

    # union ids
    ids = list({*(x[0] for x in dense), *(x[0] for x in bm25)})
    scored = []
    for id_ in ids:
        # get a representative (doc, meta)
        ref = next((x for x in dense if x[0] == id_), None) or next((x for x in bm25 if x[0] == id_), None)
        rrf = 0.0
        if id_ in d_rank: rrf += 1.0 / (k + d_rank[id_])
        if id_ in b_rank: rrf += 1.0 / (k + b_rank[id_])
        scored.append((id_, ref[1], ref[2], rrf))
    scored.sort(key=lambda x: x[3], reverse=True)
    return scored[:keep]
