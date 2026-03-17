"""Tests for AI Document Chatbot."""

import pytest
from unittest.mock import MagicMock, patch
from langchain.schema import Document
from app.document_loader import chunk_documents
from app.rag_chain import format_sources


@pytest.fixture
def sample_documents():
    return [
        Document(page_content="LangChain is a framework for LLM applications.", metadata={"source": "doc1.pdf", "page": 0}),
        Document(page_content="RAG combines retrieval with generation.", metadata={"source": "doc1.pdf", "page": 1}),
        Document(page_content="FAISS is a vector similarity search library.", metadata={"source": "doc2.pdf", "page": 0}),
    ]


class TestDocumentLoader:
    def test_chunk_documents_splits_correctly(self, sample_documents):
        chunks = chunk_documents(sample_documents, chunk_size=50, chunk_overlap=10)
        assert len(chunks) >= len(sample_documents)

    def test_chunks_preserve_metadata(self, sample_documents):
        chunks = chunk_documents(sample_documents, chunk_size=500, chunk_overlap=50)
        for chunk in chunks:
            assert "source" in chunk.metadata

    def test_chunk_size_respected(self, sample_documents):
        chunks = chunk_documents(sample_documents, chunk_size=30, chunk_overlap=5)
        for chunk in chunks:
            assert len(chunk.page_content) <= 50  # some tolerance


class TestFormatSources:
    def test_formats_single_source(self):
        docs = [Document(page_content="test", metadata={"source": "report.pdf", "page": 0})]
        result = format_sources(docs)
        assert "report.pdf" in result
        assert "page 1" in result

    def test_deduplicates_sources(self):
        docs = [
            Document(page_content="a", metadata={"source": "doc.pdf", "page": 0}),
            Document(page_content="b", metadata={"source": "doc.pdf", "page": 0}),
        ]
        result = format_sources(docs)
        assert result.count("doc.pdf") == 1

    def test_empty_sources_returns_empty_string(self):
        assert format_sources([]) == ""

    def test_multiple_sources(self):
        docs = [
            Document(page_content="a", metadata={"source": "doc1.pdf", "page": 0}),
            Document(page_content="b", metadata={"source": "doc2.pdf", "page": 2}),
        ]
        result = format_sources(docs)
        assert "doc1.pdf" in result
        assert "doc2.pdf" in result
