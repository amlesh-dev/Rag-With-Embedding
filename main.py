import os

from dotenv import load_dotenv

load_dotenv(dotenv_path=".env.dev")

from flask import Flask, jsonify, request

import db
import rag

app = Flask(__name__)


@app.get("/health")
def health():
    """Simple liveness check."""
    doc_count = db.count_documents()
    return jsonify({"status": "ok", "document_count": doc_count})


@app.post("/ingest")
def ingest():
    """
    Ingest one or more text chunks into the knowledge base.

    Body (JSON):
        documents: list of objects with:
            - text      (str, required)
            - metadata  (dict, optional)

    Example:
        {
            "documents": [
                {"text": "Paris is the capital of France.", "metadata": {"source": "geography"}},
                {"text": "The Eiffel Tower is 330 meters tall."}
            ]
        }
    """
    body = request.get_json(force=True, silent=True)
    if not body or "documents" not in body:
        return jsonify({"error": "Request body must contain a 'documents' key."}), 400

    documents = body["documents"]
    if not isinstance(documents, list) or len(documents) == 0:
        return jsonify({"error": "'documents' must be a non-empty list."}), 400

    texts = []
    metadatas = []
    for i, doc in enumerate(documents):
        if "text" not in doc or not isinstance(doc["text"], str) or not doc["text"].strip():
            return jsonify({"error": f"documents[{i}] must have a non-empty 'text' field."}), 400
        texts.append(doc["text"])
        metadatas.append(doc.get("metadata", {}))

    inserted_ids = rag.ingest_texts(texts, metadatas)
    return jsonify({"inserted": len(inserted_ids), "ids": inserted_ids}), 201


@app.post("/query")
def query():
    """
    Query the RAG pipeline.

    Body (JSON):
        question  (str, required)
        top_k     (int, optional, default from env TOP_K)

    Example:
        {"question": "How tall is the Eiffel Tower?", "top_k": 3}
    """
    body = request.get_json(force=True, silent=True)
    if not body or "question" not in body:
        return jsonify({"error": "Request body must contain a 'question' key."}), 400

    question = body["question"]
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "'question' must be a non-empty string."}), 400

    top_k = body.get("top_k", int(os.getenv("TOP_K", 5)))

    result = rag.query(question, top_k=top_k)
    return jsonify(result)


@app.get("/documents/count")
def documents_count():
    """Return the total number of documents stored."""
    return jsonify({"count": db.count_documents()})


@app.delete("/documents")
def delete_all_documents():
    """Delete all documents from the knowledge base."""
    deleted = db.clear_collection()
    return jsonify({"deleted": deleted})


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
