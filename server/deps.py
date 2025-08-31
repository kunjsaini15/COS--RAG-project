# server/deps.py
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
client = OpenAI(api_key=OPENAI_API_KEY)

# server/deps.py  (only this line changes)
EMBEDDING_MODEL = "text-embedding-3-large"   # 3072-dim, higher quality
   # 1536-d

BASE_DIR = Path(__file__).resolve().parents[1]  # repo root
DB_PATH = str(BASE_DIR / "chroma_data")

chroma = chromadb.PersistentClient(path=DB_PATH)

ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_API_KEY,
    model_name=EMBEDDING_MODEL,
)

collection = chroma.get_or_create_collection(
    name="campus",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"},
)
