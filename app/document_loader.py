"""
Document Loader
Handles PDF, TXT, and DOCX file loading and text chunking
for the RAG (Retrieval-Augmented Generation) pipeline.
"""

import os
import logging
from typing import List
from pathlib import Path

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}


def load_document(file_path: str) -> List[Document]:
    """
    Load a single document based on its file extension.

    Args:
        file_path: Path to the document

    Returns:
        List of LangChain Document objects
    """
    ext = Path(file_path).suffix.lower()
    logger.info(f"Loading document: {file_path} [{ext}]")

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt" or ext == ".md":
        loader = TextLoader(file_path, encoding="utf-8")
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTENSIONS}")

    docs = loader.load()
    logger.info(f"  Loaded {len(docs)} page(s) from {Path(file_path).name}")
    return docs


def load_documents_from_directory(directory: str) -> List[Document]:
    """
    Load all supported documents from a directory.

    Args:
        directory: Path to folder containing documents

    Returns:
        Combined list of Document objects
    """
    all_docs = []
    path = Path(directory)

    for ext in SUPPORTED_EXTENSIONS:
        files = list(path.glob(f"*{ext}"))
        for file in files:
            try:
                docs = load_document(str(file))
                all_docs.extend(docs)
            except Exception as e:
                logger.error(f"Failed to load {file}: {e}")

    logger.info(f"Loaded {len(all_docs)} total document(s) from {directory}")
    return all_docs


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split documents into overlapping chunks for vector storage.

    Args:
        documents: List of loaded Document objects
        chunk_size: Maximum characters per chunk
        chunk_overlap: Characters to overlap between chunks

    Returns:
        List of chunked Document objects
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)
    logger.info(f"Split {len(documents)} document(s) into {len(chunks)} chunks")
    return chunks
