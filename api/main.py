"""
Async FastAPI service for document Q&A.

Run with:  uvicorn api.main:app --reload
Docs at:   http://127.0.0.1:8000/docs

Endpoints
    GET  /health      status, storage and vector backend
    POST /documents   upload files: store originals, chunk, index
    GET  /documents   indexed documents and their chunk counts
    POST /ask         hybrid search + rerank + grounded answer with citations
"""

import asyncio
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

load_dotenv()

from app import answer as answer_module
from app.document_loader import SUPPORTED_EXTENSIONS, chunk_documents, load_document
from app.hybrid_retriever import (
    CrossEncoderReranker,
    DocumentIndex,
    SearchFilters,
    make_vector_backend,
)
from app.storage import DocumentStorage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

state: dict = {}


def build_index() -> DocumentIndex:
    use_reranker = os.getenv("USE_RERANKER", "true").lower() == "true"
    index = DocumentIndex(
        vector_backend=make_vector_backend(),
        reranker=CrossEncoderReranker() if use_reranker else None,
    )
    index.load()
    return index


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["storage"] = DocumentStorage()
    state["index"] = build_index()
    state["write_lock"] = asyncio.Lock()  # one upload changes the index at a time
    yield
    state.clear()


app = FastAPI(title="AI Document Q&A", version="2.0", lifespan=lifespan)


# ─── Schemas ───────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    sources: Optional[List[str]] = Field(None, description="Only search these files")
    page_min: Optional[int] = Field(None, ge=1)
    page_max: Optional[int] = Field(None, ge=1)
    top_k: int = Field(4, ge=1, le=10)
    rerank: bool = True


class SourceOut(BaseModel):
    id: int
    source: str
    page: Optional[int]
    text: str
    rrf_score: float
    rerank_score: Optional[float]
    bm25_rank: Optional[int]
    vector_rank: Optional[int]


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceOut]
    latency_ms: int


# ─── Helpers that do blocking work (run in a thread pool) ──────────────────────

def _process_file(filename: str, data: bytes):
    """Load and chunk one file. Blocking (disk + parsing), so it runs in a
    thread pool and doesn't freeze the async event loop."""
    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        docs = load_document(tmp_path)
    finally:
        os.unlink(tmp_path)

    for doc in docs:
        doc.metadata["source"] = filename  # real name, not the temp path
    return chunk_documents(docs)


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    index: DocumentIndex = state["index"]
    backend = index.vector_backend.name if index.vector_backend else "none"
    return {
        "status": "ok",
        "storage": state["storage"].backend,
        "vector_backend": backend,
        "reranker": index.reranker is not None,
        "chunks": len(index.chunks),
    }


@app.post("/documents")
async def upload_documents(files: List[UploadFile] = File(...)):
    storage: DocumentStorage = state["storage"]
    index: DocumentIndex = state["index"]
    report = []

    for file in files:
        name = Path(file.filename or "").name
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, f"{name}: unsupported type. Use {sorted(SUPPORTED_EXTENSIONS)}")

        data = await file.read()
        location = await run_in_threadpool(storage.save, name, data)
        chunks = await run_in_threadpool(_process_file, name, data)

        async with state["write_lock"]:
            added = await run_in_threadpool(index.add_chunks, chunks)
            await run_in_threadpool(index.save)

        report.append({"file": name, "stored_at": location, "chunks_added": added})

    return {"uploaded": report, "total_chunks": len(index.chunks)}


@app.get("/documents")
async def list_documents():
    return {"documents": state["index"].sources()}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    index: DocumentIndex = state["index"]
    if not index.chunks:
        raise HTTPException(400, "No documents indexed yet. Upload with POST /documents.")

    started = time.perf_counter()
    filters = SearchFilters(sources=req.sources, page_min=req.page_min, page_max=req.page_max)

    # Retrieval is CPU and disk work, so it runs in a thread.
    results = await run_in_threadpool(
        index.search, req.question, req.top_k, filters, 20, req.rerank
    )
    docs = [r.document for r in results]

    # The LLM call is network I/O, so it is awaited directly.
    text = await answer_module.generate_answer(req.question, docs)

    sources = [
        SourceOut(
            id=i,
            source=r.document.metadata.get("source", "unknown"),
            page=(r.document.metadata["page"] + 1) if "page" in r.document.metadata else None,
            text=r.document.page_content[:300],
            rrf_score=round(r.rrf_score, 5),
            rerank_score=round(r.rerank_score, 4) if r.rerank_score is not None else None,
            bm25_rank=r.bm25_rank,
            vector_rank=r.vector_rank,
        )
        for i, r in enumerate(results, start=1)
    ]
    latency = int((time.perf_counter() - started) * 1000)
    return AskResponse(answer=text, sources=sources, latency_ms=latency)
