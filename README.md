# AI Document Q&A Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload PDFs, TXTs, or DOCX files and ask questions about them in natural language. Built with LangChain, FAISS, OpenAI GPT, and Streamlit.

## Features
- 📄 Upload multiple documents (PDF, TXT, DOCX, Markdown)
- 💬 Conversational memory — follows context across questions
- 🔍 Source citations — shows exactly which page/document the answer came from
- ⚡ FAISS vector store for fast semantic search
- 🔄 Streaming responses from OpenAI GPT

## Architecture

```
ai-document-chatbot/
├── app/
│   ├── document_loader.py   # PDF/TXT/DOCX loading + chunking
│   └── rag_chain.py         # LangChain RAG chain with memory
├── vectorstore/
│   └── vector_store.py      # FAISS index management
├── tests/
│   └── test_chatbot.py      # Unit tests
└── streamlit_app.py         # Streamlit UI
```

## How It Works (RAG Pipeline)

```
User uploads PDF
      ↓
Load & chunk documents (RecursiveCharacterTextSplitter)
      ↓
Embed chunks (OpenAI text-embedding-3-small)
      ↓
Store in FAISS vector index
      ↓
User asks question
      ↓
Retrieve top-k relevant chunks (similarity search)
      ↓
Feed chunks + question to GPT → grounded answer
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set your OpenAI API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Run the app
streamlit run streamlit_app.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Tech Stack
- **LangChain** — RAG chain, memory, document loaders
- **OpenAI GPT** — Language model for answer generation
- **FAISS** — Vector similarity search
- **Streamlit** — Interactive web UI
- **PyPDF** — PDF text extraction
