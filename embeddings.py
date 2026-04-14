import os
import google.generativeai as genai

_initialized = False

def _init_genai():
    global _initialized
    if not _initialized:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is not set")
        genai.configure(api_key=api_key)
        _initialized = True

def embed(text: str) -> list[float]:
    """Embed a single string using Google Gemini embeddings."""
    _init_genai()
    model = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    result = genai.embed_content(
        model=model,
        content=text,
        task_type="retrieval_query"
    )
    return result['embedding']

def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings using Google Gemini embeddings."""
    _init_genai()
    model = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    result = genai.embed_content(
        model=model,
        content=texts,
        task_type="retrieval_document"
    )
    return result['embedding']
