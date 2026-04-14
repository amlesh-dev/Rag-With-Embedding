import os
import google.generativeai as genai

from db import retrieve
from embeddings import embed, embed_batch
import db

_model = None

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided "
    "context excerpts. If the context does not contain enough information to answer, "
    "say so honestly. Do not make up information."
)


def _get_model():
    global _model
    if _model is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is not set")
        genai.configure(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        _model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=SYSTEM_PROMPT
        )
    return _model


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

def ingest_texts(texts: list[str], metadatas: list[dict] | None = None) -> list[str]:
    """
    Embed and store a list of text chunks.
    Returns the list of inserted document ids.
    """
    if metadatas is None:
        metadatas = [{} for _ in texts]

    embeddings = embed_batch(texts)
    records = [
        {"text": t, "embedding": e, "metadata": m}
        for t, e, m in zip(texts, embeddings, metadatas)
    ]
    return db.insert_documents(records)


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

def query(question: str, top_k: int | None = None) -> dict:
    """
    Full RAG pipeline:
      1. Embed the question.
      2. Retrieve top-k relevant chunks from MongoDB.
      3. Build a prompt with context and call Gemini.
      4. Return the answer and the source chunks.
    """
    if top_k is None:
        top_k = int(os.getenv("TOP_K", 5))

    # Step 1 – embed the question
    q_embedding = embed(question)

    # Step 2 – retrieve relevant chunks
    chunks = retrieve(q_embedding, top_k=top_k)

    if not chunks:
        return {
            "answer": "No relevant documents found in the knowledge base.",
            "sources": [],
        }

    # Step 3 – build context string
    context_parts = [
        f"[{i + 1}] {chunk['text']}" for i, chunk in enumerate(chunks)
    ]
    context = "\n\n".join(context_parts)

    user_message = (
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    # Step 4 – call Gemini
    model = _get_model()
    response = model.generate_content(user_message)

    answer = response.text

    return {
        "answer": answer,
        "sources": chunks,
    }
