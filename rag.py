import os

import anthropic

from db import retrieve
from embeddings import embed, embed_batch
import db

_anthropic_client: anthropic.Anthropic | None = None

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided "
    "context excerpts. If the context does not contain enough information to answer, "
    "say so honestly. Do not make up information."
)


def _get_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _anthropic_client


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
      3. Build a prompt with context and call Claude.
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

    # Step 4 – call Claude
    client = _get_client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    answer = response.content[0].text

    return {
        "answer": answer,
        "sources": chunks,
    }
