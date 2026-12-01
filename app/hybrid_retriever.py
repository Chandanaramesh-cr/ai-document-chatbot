"""
Hybrid Retriever
Combines keyword search (BM25) and semantic search (FAISS or ChromaDB),
merges the two ranked lists with Reciprocal Rank Fusion (RRF), applies
metadata filters, and reranks the best candidates with a cross-encoder.

Pipeline for one question:
    filters -> BM25 top N  +  vector top N  -> RRF merge -> cross-encoder rerank -> top k
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from langchain.schema import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

INDEX_DIR = "vectorstore"
CHUNKS_FILE = "chunks.json"
RRF_K = 60  # standard constant; stops the top ranks from dominating too much


# ─── Small helpers ─────────────────────────────────────────────────────────────

def tokenize(text: str) -> List[str]:
    """Lowercase word tokens for BM25. Keeps underscores so names like
    'response_model' stay one token."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[str]], k: int = RRF_K) -> List[tuple]:
    """Merge ranked lists of ids using only their rank positions.

    Each id scores 1 / (k + rank) for every list it appears in. BM25 scores
    and cosine scores are on different scales, so ranks are compared, not scores.
    Returns (id, score) pairs, best first.
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


@dataclass
class SearchFilters:
    """Metadata filters. Anything left as None is not filtered."""
    sources: Optional[List[str]] = None
    page_min: Optional[int] = None  # 1-based, inclusive
    page_max: Optional[int] = None

    def is_empty(self) -> bool:
        return not self.sources and self.page_min is None and self.page_max is None

    def matches(self, metadata: dict) -> bool:
        if self.sources and metadata.get("source") not in self.sources:
            return False
        page = metadata.get("page")
        if page is not None:
            page_number = int(page) + 1  # loaders store pages 0-based
            if self.page_min is not None and page_number < self.page_min:
                return False
            if self.page_max is not None and page_number > self.page_max:
                return False
        return True

    def to_chroma_where(self) -> Optional[dict]:
        """Same filters in ChromaDB syntax, so Chroma can filter BEFORE searching."""
        conditions = []
        if self.sources:
            conditions.append({"source": {"$in": list(self.sources)}})
        if self.page_min is not None:
            conditions.append({"page": {"$gte": self.page_min - 1}})
        if self.page_max is not None:
            conditions.append({"page": {"$lte": self.page_max - 1}})
        if not conditions:
            return None
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}


@dataclass
class SearchResult:
    document: Document
    rrf_score: float
    rerank_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None


# ─── Vector backends ───────────────────────────────────────────────────────────

class FaissBackend:
    """FAISS is very fast but has no metadata filtering of its own here,
    so we over-fetch and filter afterwards (post-filtering)."""

    name = "faiss"

    def __init__(self, embeddings, persist_dir: str = INDEX_DIR):
        from langchain_community.vectorstores import FAISS

        self._faiss_cls = FAISS
        self.embeddings = embeddings
        self.path = os.path.join(persist_dir, "faiss_index")
        self.store = None

    def add(self, chunks: List[Document]) -> None:
        if self.store is None:
            self.store = self._faiss_cls.from_documents(chunks, self.embeddings)
        else:
            self.store.add_documents(chunks)

    def search(self, query: str, k: int, filters: SearchFilters) -> List[str]:
        if self.store is None:
            return []
        fetch_k = k if filters.is_empty() else k * 5
        docs = self.store.similarity_search(query, k=fetch_k)
        hits = [d.metadata["chunk_id"] for d in docs if filters.matches(d.metadata)]
        return hits[:k]

    def save(self) -> None:
        if self.store is not None:
            os.makedirs(self.path, exist_ok=True)
            self.store.save_local(self.path)

    def load(self) -> bool:
        if not os.path.exists(self.path):
            return False
        self.store = self._faiss_cls.load_local(
            self.path, self.embeddings, allow_dangerous_deserialization=True
        )
        return True


class ChromaBackend:
    """ChromaDB stores metadata next to each vector, so it can filter
    BEFORE the similarity search (pre-filtering). Persists automatically."""

    name = "chroma"

    def __init__(self, embeddings, persist_dir: str = INDEX_DIR):
        from langchain_community.vectorstores import Chroma

        self.store = Chroma(
            collection_name="documents",
            embedding_function=embeddings,
            persist_directory=os.path.join(persist_dir, "chroma"),
        )

    def add(self, chunks: List[Document]) -> None:
        self.store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])

    def search(self, query: str, k: int, filters: SearchFilters) -> List[str]:
        docs = self.store.similarity_search(query, k=k, filter=filters.to_chroma_where())
        return [d.metadata["chunk_id"] for d in docs]

    def save(self) -> None:
        pass  # Chroma writes to disk on its own

    def load(self) -> bool:
        return True


def make_vector_backend(name: Optional[str] = None):
    """Pick the vector store from VECTOR_BACKEND (faiss | chroma | none)."""
    name = (name or os.getenv("VECTOR_BACKEND", "faiss")).lower()
    if name == "none":
        logger.warning("Vector search disabled: running BM25 only")
        return None

    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    if name == "chroma":
        return ChromaBackend(embeddings)
    return FaissBackend(embeddings)


# ─── Reranker ──────────────────────────────────────────────────────────────────

class CrossEncoderReranker:
    """Reads the question and each chunk TOGETHER, so it judges relevance more
    accurately than embeddings, but it is slow. That's why it only sees the
    top candidates after RRF, never the whole collection."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading reranker {self.model_name}")
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, texts: List[str]) -> List[float]:
        model = self._load()
        return [float(s) for s in model.predict([(query, t) for t in texts])]


# ─── The index that ties it together ───────────────────────────────────────────

@dataclass
class DocumentIndex:
    vector_backend: Optional[object] = None
    reranker: Optional[CrossEncoderReranker] = None
    persist_dir: str = INDEX_DIR
    chunks: Dict[str, Document] = field(default_factory=dict)
    _ids: List[str] = field(default_factory=list)
    _bm25: Optional[BM25Okapi] = None
    _token_sets: List[set] = field(default_factory=list)

    def add_chunks(self, chunks: List[Document]) -> int:
        """Give every chunk a stable id, then index it for both searches."""
        new_chunks = []
        for i, chunk in enumerate(chunks):
            meta = chunk.metadata
            chunk_id = f"{meta.get('source', 'doc')}::p{meta.get('page', 0)}::c{i}"
            if chunk_id in self.chunks:
                continue
            meta["chunk_id"] = chunk_id
            self.chunks[chunk_id] = chunk
            new_chunks.append(chunk)

        if new_chunks and self.vector_backend is not None:
            self.vector_backend.add(new_chunks)
        self._rebuild_bm25()
        return len(new_chunks)

    def _rebuild_bm25(self) -> None:
        # BM25 needs corpus-wide statistics (how rare each word is), so it is
        # rebuilt when documents are added. Fine at this scale.
        self._ids = list(self.chunks)
        corpus = [tokenize(self.chunks[i].page_content) for i in self._ids]
        self._token_sets = [set(tokens) for tokens in corpus]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def bm25_search(self, query: str, k: int, filters: SearchFilters) -> List[str]:
        if self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        scores = self._bm25.get_scores(query_tokens)
        # Only chunks sharing at least one word with the query count as keyword
        # hits. (Checking score > 0 is not enough: in very small collections
        # BM25's rarity weight can go negative even for real matches.)
        matching = [i for i in range(len(self._ids)) if self._token_sets[i] & set(query_tokens)]
        ranked = sorted(matching, key=lambda i: scores[i], reverse=True)
        hits = []
        for i in ranked:
            chunk_id = self._ids[i]
            if filters.matches(self.chunks[chunk_id].metadata):
                hits.append(chunk_id)
            if len(hits) == k:
                break
        return hits

    def search(
        self,
        query: str,
        top_k: int = 4,
        filters: Optional[SearchFilters] = None,
        candidate_k: int = 20,
        rerank: bool = True,
    ) -> List[SearchResult]:
        filters = filters or SearchFilters()

        bm25_ids = self.bm25_search(query, candidate_k, filters)
        vector_ids = (
            self.vector_backend.search(query, candidate_k, filters)
            if self.vector_backend is not None
            else []
        )

        fused = reciprocal_rank_fusion([bm25_ids, vector_ids])
        results = [
            SearchResult(
                document=self.chunks[cid],
                rrf_score=score,
                bm25_rank=bm25_ids.index(cid) + 1 if cid in bm25_ids else None,
                vector_rank=vector_ids.index(cid) + 1 if cid in vector_ids else None,
            )
            for cid, score in fused
            if cid in self.chunks
        ]

        if rerank and self.reranker is not None and results:
            pool = results[:candidate_k]
            scores = self.reranker.score(query, [r.document.page_content for r in pool])
            for result, s in zip(pool, scores):
                result.rerank_score = s
            results = sorted(pool, key=lambda r: r.rerank_score, reverse=True)

        return results[:top_k]

    def sources(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for chunk in self.chunks.values():
            src = chunk.metadata.get("source", "unknown")
            counts[src] = counts.get(src, 0) + 1
        return counts

    # Persistence: BM25 is rebuilt from the saved chunks on startup.
    def save(self) -> None:
        os.makedirs(self.persist_dir, exist_ok=True)
        data = [{"text": c.page_content, "metadata": c.metadata} for c in self.chunks.values()]
        Path(self.persist_dir, CHUNKS_FILE).write_text(json.dumps(data))
        if self.vector_backend is not None:
            self.vector_backend.save()

    def load(self) -> bool:
        path = Path(self.persist_dir, CHUNKS_FILE)
        if not path.exists():
            return False
        for item in json.loads(path.read_text()):
            doc = Document(page_content=item["text"], metadata=item["metadata"])
            self.chunks[doc.metadata["chunk_id"]] = doc
        if self.vector_backend is not None:
            self.vector_backend.load()
        self._rebuild_bm25()
        logger.info(f"Loaded {len(self.chunks)} chunks from disk")
        return True
