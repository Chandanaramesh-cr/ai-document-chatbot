"""Tests for hybrid retrieval, metadata filtering, storage and the API.
None of these need an API key: vector search and the LLM are switched off or mocked."""

import pytest
from fastapi.testclient import TestClient
from langchain.schema import Document

from app.answer import NOT_FOUND, build_messages
from app.hybrid_retriever import DocumentIndex, SearchFilters, reciprocal_rank_fusion, tokenize
from app.storage import DocumentStorage


@pytest.fixture
def index(tmp_path):
    idx = DocumentIndex(vector_backend=None, reranker=None, persist_dir=str(tmp_path / "vs"))
    idx.add_chunks([
        Document(page_content="Refunds are allowed within 30 days of purchase.", metadata={"source": "policy.pdf", "page": 0}),
        Document(page_content="Shipping takes 5 business days.", metadata={"source": "policy.pdf", "page": 3}),
        Document(page_content="The refund form is on the account page.", metadata={"source": "faq.pdf", "page": 0}),
        Document(page_content="Use response_model to declare the output schema.", metadata={"source": "fastapi.md"}),
    ])
    return idx


class TestRRF:
    def test_doc_in_both_lists_wins(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])
        assert fused[0][0] in {"a", "b"}
        assert {fused[0][0], fused[1][0]} == {"a", "b"}

    def test_score_formula(self):
        fused = dict(reciprocal_rank_fusion([["x"], ["x"]], k=60))
        assert fused["x"] == pytest.approx(2 / 61)

    def test_empty_lists(self):
        assert reciprocal_rank_fusion([[], []]) == []


class TestBM25:
    def test_tokenize_keeps_identifiers(self):
        assert "response_model" in tokenize("Use response_model here")

    def test_keyword_match_ranks_first(self, index):
        results = index.search("response_model schema", top_k=1)
        assert results[0].document.metadata["source"] == "fastapi.md"

    def test_no_matching_words_returns_nothing(self, index):
        assert index.search("quantum entanglement", top_k=3) == []


class TestMetadataFilters:
    def test_source_filter(self, index):
        results = index.search("refund", top_k=5, filters=SearchFilters(sources=["faq.pdf"]))
        assert results and all(r.document.metadata["source"] == "faq.pdf" for r in results)

    def test_page_range_is_one_based(self, index):
        results = index.search("shipping refunds", top_k=5, filters=SearchFilters(page_min=4, page_max=4))
        assert [r.document.metadata["page"] for r in results] == [3]

    def test_chroma_where_clause(self):
        where = SearchFilters(sources=["a.pdf"], page_min=2).to_chroma_where()
        assert where == {"$and": [{"source": {"$in": ["a.pdf"]}}, {"page": {"$gte": 1}}]}

    def test_empty_filter(self):
        assert SearchFilters().is_empty()
        assert SearchFilters().to_chroma_where() is None


class TestIndex:
    def test_duplicate_chunks_not_added_twice(self, index):
        before = len(index.chunks)
        index.add_chunks([Document(page_content="Refunds are allowed within 30 days of purchase.",
                                   metadata={"source": "policy.pdf", "page": 0})])
        assert len(index.chunks) == before

    def test_save_and_load(self, index, tmp_path):
        index.save()
        fresh = DocumentIndex(vector_backend=None, persist_dir=index.persist_dir)
        assert fresh.load()
        assert fresh.sources() == index.sources()
        assert fresh.search("refund", top_k=1)


class TestAnswerPrompt:
    def test_sources_are_numbered_with_pages(self):
        docs = [Document(page_content="x", metadata={"source": "a.pdf", "page": 1})]
        human = build_messages("q?", docs)[1][1]
        assert "[1] (a.pdf, page 2)" in human
        assert NOT_FOUND in build_messages("q?", docs)[0][1]


class TestStorage:
    def test_local_fallback(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("S3_BUCKET", raising=False)
        storage = DocumentStorage()
        assert storage.backend == "local"
        storage.save("../../evil/name.txt", b"hi")
        assert storage.list_files() == ["name.txt"]  # folder parts stripped


class TestAPI:
    @pytest.fixture
    def client(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("S3_BUCKET", raising=False)
        monkeypatch.setenv("VECTOR_BACKEND", "none")
        monkeypatch.setenv("USE_RERANKER", "false")

        from api import main

        async def fake_answer(question, docs):
            return f"Answer from {len(docs)} source(s) [1]"

        monkeypatch.setattr(main.answer_module, "generate_answer", fake_answer)
        with TestClient(main.app) as c:
            yield c

    def test_upload_then_ask(self, client):
        files = {"files": ("notes.txt", b"Refunds are allowed within 30 days.\n\nShipping takes 5 days.", "text/plain")}
        up = client.post("/documents", files=files)
        assert up.status_code == 200
        assert up.json()["uploaded"][0]["chunks_added"] >= 1

        assert client.get("/documents").json()["documents"] == {"notes.txt": up.json()["total_chunks"]}

        res = client.post("/ask", json={"question": "how long for refunds", "sources": ["notes.txt"]})
        body = res.json()
        assert res.status_code == 200
        assert body["sources"][0]["source"] == "notes.txt"
        assert "[1]" in body["answer"]

    def test_ask_before_upload_is_400(self, client):
        assert client.post("/ask", json={"question": "anything?"}).status_code == 400

    def test_rejects_unsupported_file(self, client):
        files = {"files": ("image.png", b"x", "image/png")}
        assert client.post("/documents", files=files).status_code == 400

    def test_health(self, client):
        body = client.get("/health").json()
        assert body["storage"] == "local" and body["vector_backend"] == "none"
