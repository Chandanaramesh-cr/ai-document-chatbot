"""
RAG Chain
Implements Retrieval-Augmented Generation using LangChain.
Retrieves relevant document chunks and feeds them to the LLM
to generate grounded, citation-aware answers.
"""

import os
import logging
from typing import List, Dict, Any

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain.schema import Document

logger = logging.getLogger(__name__)

# ─── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an intelligent document assistant. Your job is to answer questions
accurately based ONLY on the provided document context.

Rules:
- Answer only from the provided context. Do not make up information.
- If the answer is not in the context, say "I couldn't find that in the uploaded documents."
- Always be concise and clear.
- When possible, quote or reference the specific part of the document.
- If asked about something outside the documents, politely redirect.

Context:
{context}
"""

CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template("""
Given the following conversation history and a follow-up question,
rephrase the follow-up question to be a standalone question.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:
""")


def build_rag_chain(retriever, model: str = "gpt-3.5-turbo", temperature: float = 0.0):
    """
    Build a conversational RAG chain with memory.

    Args:
        retriever: LangChain retriever (from VectorStoreManager)
        model: OpenAI model name
        temperature: LLM temperature (0 = deterministic)

    Returns:
        ConversationalRetrievalChain
    """
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        streaming=True,
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=5,  # keep last 5 turns
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template("{question}"),
    ])

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": qa_prompt},
        return_source_documents=True,
        verbose=False,
    )

    logger.info(f"RAG chain built with model={model}")
    return chain


def format_sources(source_docs: List[Document]) -> str:
    """Format source document references for display."""
    if not source_docs:
        return ""

    sources = []
    seen = set()
    for doc in source_docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        ref = f"{source}" + (f" (page {page + 1})" if page != "" else "")
        if ref not in seen:
            sources.append(ref)
            seen.add(ref)

    return "\n".join(f"📄 {s}" for s in sources)


def ask(chain, question: str) -> Dict[str, Any]:
    """
    Ask a question through the RAG chain.

    Args:
        chain: Built ConversationalRetrievalChain
        question: User's question

    Returns:
        Dict with 'answer' and 'sources'
    """
    logger.info(f"Processing question: {question[:80]}...")
    result = chain.invoke({"question": question})

    return {
        "answer": result["answer"],
        "sources": format_sources(result.get("source_documents", [])),
    }
