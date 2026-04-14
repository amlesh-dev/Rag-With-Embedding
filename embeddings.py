import os
from sentence_transformers import SentenceTransformer

_model = None


def get_model() -> SentenceTransformer:
    """Lazy-load the embedding model once."""
    global _model
    if _model is None:
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        _model = SentenceTransformer(model_name)
    return _model


def embed(text: str) -> list[float]:
    """Embed a single string and return as a plain Python list."""
    return get_model().encode(text, convert_to_numpy=True).tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings and return as a list of plain Python lists."""
    return get_model().encode(texts, convert_to_numpy=True).tolist()
