# Rag-With-Embedding

A simple Retrieval-Augmented Generation (RAG) pipeline built with Python, Flask, MongoDB, and Google Gemini.

This project enables you to ingest text documents, store their embeddings in MongoDB, and query them using Google's Gemini models (both for embeddings and text generation).

## Features
- **Document Ingestion**: Convert text chunks into vector embeddings and store them in MongoDB.
- **RAG Pipeline**: Perform semantic search on stored documents to retrieve relevant context for user queries.
- **Google Gemini Integration**: Use `gemini-1.5-flash` for high-quality responses and `embedding-001` for vector representations.
- **Flexible Storage**: Uses MongoDB for document and embedding storage.

## Tech Stack
- **Language**: Python 3.x
- **Framework**: Flask
- **Database**: MongoDB
- **AI Models**: Google Generative AI (Gemini)
- **Vector Math**: NumPy

## Prerequisites
- Python 3.8+
- MongoDB instance (Local or Atlas)
- Google AI API Key (from [Google AI Studio](https://aistudio.google.com/))

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/amlesh-dev/Rag-With-Embedding.git
   cd Rag-With-Embedding
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   Create a `.env.dev` file (or set these in your shell):
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   MONGODB_URI=mongodb://localhost:27017
   MONGODB_DB=rag_db
   MONGODB_COLLECTION=documents
   GEMINI_MODEL=gemini-1.5-flash
   EMBEDDING_MODEL=models/embedding-001
   TOP_K=5
   FLASK_PORT=5000
   FLASK_DEBUG=true
   ```

## Usage

### 1. Run the Flask Server
```bash
python main.py
```

### 2. Ingest Documents
Send a POST request to `/ingest` with the text you want to index:
```bash
curl -X POST http://localhost:5000/ingest \
     -H "Content-Type: application/json" \
     -d '{
       "documents": [
         {"text": "Paris is the capital of France.", "metadata": {"source": "wiki"}},
         {"text": "The Eiffel Tower is 330 meters tall.", "metadata": {"source": "travel"}}
       ]
     }'
```

### 3. Query the Pipeline
Send a POST request to `/query` to get an answer based on your documents:
```bash
curl -X POST http://localhost:5000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "How tall is the Eiffel Tower?", "top_k": 3}'
```

### 4. Health Check
```bash
curl http://localhost:5000/health
```

## Project Structure
- `main.py`: Flask entry point and API routes.
- `rag.py`: Core RAG logic (orchestration).
- `embeddings.py`: Google Gemini embedding utility.
- `db.py`: MongoDB interaction and local vector similarity.
- `requirements.txt`: Project dependencies.

## License
MIT
