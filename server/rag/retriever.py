from typing import List, Dict, Any
from .safety import normalize_hinglish
from ..deps import client, EMBEDDING_MODEL, collection

def embed_texts(texts: List[str]) -> List[List[float]]:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]

def add_to_index(texts: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
    vecs = embed_texts(texts)
    collection.add(documents=texts, embeddings=vecs, metadatas=metadatas, ids=ids)

def search(q: str, k: int = 12) -> List[Dict[str, Any]]:
    qn = normalize_hinglish(q)
    qvec = embed_texts([qn])[0]
    res = collection.query(query_embeddings=[qvec], n_results=k)
    hits = []
    for i in range(len(res["ids"][0])):
        hits.append({
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "metadata": res["metadatas"][0][i],
            "distance": res["distances"][0][i] if "distances" in res else None,
        })
    return hits