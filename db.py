import os
from datetime import datetime, timezone

import numpy as np
from pymongo import MongoClient
from pymongo.collection import Collection

_client: MongoClient | None = None


def get_collection() -> Collection:
    """Return the MongoDB collection, creating the client lazily."""
    global _client
    if _client is None:
        uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        _client = MongoClient(uri)

    db_name = os.getenv("MONGODB_DB", "rag_db")
    col_name = os.getenv("MONGODB_COLLECTION", "documents")
    return _client[db_name][col_name]


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------

def insert_document(text: str, embedding: list[float], metadata: dict | None = None) -> str:
    """Insert a single document with its embedding. Returns the inserted id."""
    col = get_collection()
    doc = {
        "text": text,
        "embedding": embedding,
        "metadata": metadata or {},
        "created_at": datetime.now(timezone.utc),
    }
    result = col.insert_one(doc)
    return str(result.inserted_id)


def insert_documents(records: list[dict]) -> list[str]:
    """
    Bulk-insert documents.
    Each record must have 'text', 'embedding', and optionally 'metadata'.
    Returns list of inserted ids.
    """
    col = get_collection()
    now = datetime.now(timezone.utc)
    docs = [
        {
            "text": r["text"],
            "embedding": r["embedding"],
            "metadata": r.get("metadata", {}),
            "created_at": now,
        }
        for r in records
    ]
    result = col.insert_many(docs)
    return [str(oid) for oid in result.inserted_ids]


def clear_collection() -> int:
    """Delete all documents. Returns count deleted."""
    col = get_collection()
    result = col.delete_many({})
    return result.deleted_count


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def retrieve(query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """
    Fetch the top-k most similar documents using cosine similarity.
    Returns a list of dicts with keys: text, metadata, score.
    """
    col = get_collection()
    # Load all embeddings (suitable for moderate collection sizes).
    # For large collections swap this for MongoDB Atlas Vector Search.
    cursor = col.find({}, {"text": 1, "embedding": 1, "metadata": 1})

    scored: list[tuple[float, dict]] = []
    for doc in cursor:
        score = _cosine_similarity(query_embedding, doc["embedding"])
        scored.append((score, {"text": doc["text"], "metadata": doc.get("metadata", {}), "score": score}))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def count_documents() -> int:
    return get_collection().count_documents({})
