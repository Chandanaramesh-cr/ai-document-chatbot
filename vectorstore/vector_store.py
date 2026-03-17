"""
Vector Store Manager
Embeds document chunks using OpenAI embeddings and stores
them in a FAISS vector index for semantic similarity search.
"""

import os
import logging
from typing import List, Optional

from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)

VECTORSTORE_PATH = "vectorstore/faiss_index"


class VectorStoreManager:
    """
    Manages the FAISS vector store lifecycle:
    - Build from documents
    - Persist to disk
    - Load from disk
    - Similarity search
    """

    def __init__(self, persist_path: str = VECTORSTORE_PATH):
        self.persist_path = persist_path
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )
        self.vectorstore: Optional[FAISS] = None

    def build_from_documents(self, chunks: List[Document]) -> FAISS:
        """
        Create a FAISS index from document chunks.

        Args:
            chunks: List of chunked Document objects

        Returns:
            FAISS vectorstore
        """
        logger.info(f"Building FAISS index from {len(chunks)} chunks...")
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        logger.info("FAISS index built successfully")
        return self.vectorstore

    def save(self) -> None:
        """Persist the FAISS index to disk."""
        if not self.vectorstore:
            raise RuntimeError("No vectorstore to save. Call build_from_documents() first.")
        os.makedirs(self.persist_path, exist_ok=True)
        self.vectorstore.save_local(self.persist_path)
        logger.info(f"Vectorstore saved to {self.persist_path}")

    def load(self) -> FAISS:
        """Load a persisted FAISS index from disk."""
        if not os.path.exists(self.persist_path):
            raise FileNotFoundError(
                f"No vectorstore found at {self.persist_path}. "
                "Please upload and process documents first."
            )
        self.vectorstore = FAISS.load_local(
            self.persist_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info(f"Vectorstore loaded from {self.persist_path}")
        return self.vectorstore

    def add_documents(self, chunks: List[Document]) -> None:
        """Add new document chunks to an existing vectorstore."""
        if not self.vectorstore:
            self.build_from_documents(chunks)
        else:
            self.vectorstore.add_documents(chunks)
            logger.info(f"Added {len(chunks)} chunks to existing vectorstore")

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Args:
            query: User question
            k: Number of chunks to retrieve

        Returns:
            List of relevant Document chunks
        """
        if not self.vectorstore:
            raise RuntimeError("Vectorstore not initialized.")
        return self.vectorstore.similarity_search(query, k=k)

    def as_retriever(self, k: int = 4):
        """Return a LangChain retriever interface."""
        if not self.vectorstore:
            raise RuntimeError("Vectorstore not initialized.")
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

    def is_ready(self) -> bool:
        return self.vectorstore is not None or os.path.exists(self.persist_path)
