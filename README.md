# RAG System: Complete Document Q&A with LLMs

A production-ready Retrieval Augmented Generation (RAG) system built with Python, FastAPI, Streamlit, Sentence Transformers, and PostgreSQL + pgvector.

## 🚀 Key Features

- **Multi-Format Document Parsing**: PDF, DOCX, TXT, CSV, JSON document support via `DocumentLoader`.
- **Semantic Chunking**: Context-aware recursive text splitter with overlap & metadata tracking.
- **Dense Vector Embeddings**: Local embeddings powered by `sentence-transformers/all-MiniLM-L6-v2`.
- **Vector Database**: PostgreSQL with `pgvector` extension for cosine distance similarity search (with automatic in-memory fallback).
- **Multi-Provider LLM Integration**: OpenAI (`gpt-4`) & Anthropic (`claude-3`) integration with grounded prompts and fallback mode.
- **Conversational Memory**: Sliding window context retention across multi-turn sessions.
- **Query Expansion**: LLM-driven query rewriting to boost search recall.
- **Response Grounding & Citations**: Automated citation generator for chunk verification.
- **FastAPI REST API**: Fully async web service with interactive OpenAPI `/docs`.
- **Streamlit Web UI**: Interactive multi-tab dashboard for document uploading, Q&A chat, and metrics tracking.

---

## 🛠️ Project Structure

```
├── app/
│   ├── main.py              # FastAPI REST backend application
│   └── streamlit_app.py     # Streamlit web frontend application
├── src/
│   ├── document_loader.py   # Multi-format document parser
│   ├── chunking.py          # Semantic recursive chunker
│   ├── embeddings.py        # SentenceTransformer vector encoder
│   ├── vector_store.py      # PostgreSQL + pgvector store & search
│   ├── rag_pipeline.py      # End-to-end RAG workflow orchestrator
│   ├── llm_handler.py       # OpenAI / Anthropic provider interface
│   ├── conversation_manager.py # Sliding window session memory
│   ├── query_expansion.py   # Query rewriting for improved recall
│   ├── response_validation.py  # Grounding validator & citations
│   ├── metrics.py           # Operational latency & accuracy tracker
│   └── optimization.py      # Profiling and caching utilities
├── tests/
│   ├── test_rag_pipeline.py # Core unit & integration test suite
│   └── test_api.py          # API endpoint test suite
├── docker-compose.yml       # PostgreSQL pgvector service
├── Dockerfile               # Production container image build file
├── render.yaml              # Render deployment configuration
├── requirements.txt         # Python project dependencies
└── .env.example             # Configuration environment variable template
```

---

## ⚡ Quick Start

### 1. Environment Setup

```bash
# Create and activate Python virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
```

### 2. Start PostgreSQL with pgvector (Optional / Recommended)

```bash
docker-compose up -d
```

### 3. Run FastAPI Backend

```bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
FastAPI interactive Swagger documentation is available at `http://localhost:8000/docs`.

### 4. Run Streamlit UI Frontend

```bash
streamlit run app/streamlit_app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

```bash
python -m pytest tests/ -v
```

---

## 🐳 Docker Containerization

```bash
# Build image
docker build -t rag-system .

# Run container
docker run -p 8000:8000 --env-file .env rag-system
```
