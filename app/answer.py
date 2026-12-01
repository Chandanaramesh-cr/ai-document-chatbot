"""
Answer Generation
Builds a grounded prompt from the retrieved chunks and calls the LLM
asynchronously. The model must cite a numbered source for every claim
and say so when the documents don't contain the answer.
"""

import os
from typing import List

from langchain.schema import Document

NOT_FOUND = "I couldn't find that in the uploaded documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources below.

Rules:
- Every claim must cite its source like [1] or [2].
- If the sources don't contain the answer, reply exactly: "{NOT_FOUND}"
- Do not use outside knowledge. Be concise.
"""


def source_label(doc: Document) -> str:
    source = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page")
    return f"{source}, page {int(page) + 1}" if page is not None else source


def build_messages(question: str, docs: List[Document]) -> List[tuple]:
    context = "\n\n".join(
        f"[{i}] ({source_label(d)})\n{d.page_content}" for i, d in enumerate(docs, start=1)
    )
    return [
        ("system", SYSTEM_PROMPT),
        ("human", f"Sources:\n{context}\n\nQuestion: {question}"),
    ]


async def generate_answer(question: str, docs: List[Document]) -> str:
    """Async LLM call: while we wait on OpenAI, the server keeps serving
    other requests instead of blocking a worker."""
    if not docs:
        return NOT_FOUND

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    response = await llm.ainvoke(build_messages(question, docs))
    return response.content
