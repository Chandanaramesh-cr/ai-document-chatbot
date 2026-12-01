# AI Document Q&A Chatbot

A Retrieval-Augmented Generation (RAG) system for asking questions about long documents (PDF, TXT, DOCX, Markdown). It combines keyword and semantic search, reranks the results with a cross-encoder, and answers with a citation for every claim. It runs as an async FastAPI service, with a Streamlit chat UI as well.

## Features
- 📄 Upload multiple documents (PDF, TXT, DOCX, Markdown), stored in AWS S3 or locally
- 🔍 Hybrid retrieval: BM25 keyword search + vector search, merged with Reciprocal Rank Fusion
- 🎯 Cross-encoder reranking of the top candidates
- 🗂️ Metadata filtering by document and page range
- 🧠 Two vector backends: FAISS (fast) or ChromaDB (native metadata filtering)
- ⚡ Async FastAPI service with per-result scores in the response
- 📚 Answers cite numbered sources with page numbers, and say so when the documents don't have the answer
- 💬 Streamlit chat UI with conversation memory

## Architecture

```
ai-document-chatbot/
├── api/
│   └── main.py              # Async FastAPI service
├── app/
│   ├── document_loader.py   # PDF/TXT/DOCX loading + chunking
│   ├── hybrid_retriever.py  # BM25 + vector search, RRF, filters, reranking
│   ├── answer.py            # Grounded prompt + async LLM call
│   ├── storage.py           # S3 storage with local fallback
│   └── rag_chain.py         # LangChain conversational chain (Streamlit UI)
├── vectorstore/
│   └── vector_store.py      # FAISS index management (Streamlit UI)
├── tests/
│   ├── test_chatbot.py
│   └── test_hybrid.py
└── streamlit_app.py         # Streamlit UI
```

## How It Works

```
Upload document
      ↓
Store original (S3 or local) → load → chunk (1000 chars, 200 overlap)
      ↓
Index each chunk twice: BM25 (keywords) and FAISS/ChromaDB (embeddings)

Question (+ optional filters: documents, page range)
      ↓
BM25 top 20        Vector top 20      ← metadata filters applied
        ↘          ↙
   Reciprocal Rank Fusion
            ↓
   Cross-encoder rerank → top k
            ↓
   LLM answer with [1], [2] citations, or "couldn't find that"
```

**Why hybrid?** BM25 is strong on exact terms (function names, error codes, IDs). Vector search is strong on meaning when the user's words differ from the document's. Each covers the other's blind spots.

**Why RRF?** BM25 and cosine scores are on different scales, so RRF merges by rank instead: each chunk scores `1 / (60 + rank)` in every list it appears in.

**Why rerank?** A cross-encoder reads the question and chunk together, so it judges relevance more accurately than embeddings. It is slow, so it only reranks the top candidates.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env      # add your OPENAI_API_KEY
```

### API
```bash
uvicorn api.main:app --reload
```
Open http://127.0.0.1:8000/docs to try it.

```bash
# Upload
curl -F "files=@report.pdf" http://127.0.0.1:8000/documents

# Ask, limited to one document and pages 10-40
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?", "sources": ["report.pdf"], "page_min": 10, "page_max": 40}'
```

### Streamlit UI
```bash
streamlit run streamlit_app.py
```

## Configuration (.env)
| Variable | Default | Meaning |
|---|---|---|
| `VECTOR_BACKEND` | `faiss` | `faiss`, `chroma`, or `none` (BM25 only) |
| `USE_RERANKER` | `true` | Cross-encoder reranking |
| `S3_BUCKET` | empty | Store uploads in S3; empty uses `uploads/` |
| `OPENAI_MODEL` | `gpt-4o-mini` | Answer model |

## Running Tests
```bash
pytest tests/ -v
```
The tests need no API key: vector search and the LLM are switched off or mocked.

## Tech Stack
Python, FastAPI, LangChain, FAISS, ChromaDB, rank-bm25, Sentence Transformers (cross-encoder), OpenAI, AWS S3 (boto3), Streamlit, pytest
