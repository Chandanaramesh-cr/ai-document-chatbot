"""
AI Document Q&A Chatbot — Streamlit UI
Upload PDFs and chat with them using RAG + LangChain + OpenAI.

Run with: streamlit run streamlit_app.py
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from app.document_loader import load_document, chunk_documents
from vectorstore.vector_store import VectorStoreManager
from app.rag_chain import build_rag_chain, ask

# ─── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Document Chatbot",
    page_icon="🤖",
    layout="wide",
)

st.markdown("""
<style>
    .chat-message { padding: 12px; border-radius: 8px; margin: 8px 0; }
    .user-message { background: #e8f4fd; }
    .bot-message  { background: #f0f4f0; }
    .source-box   { background: #fffbf0; border-left: 3px solid #f59e0b;
                    padding: 8px 12px; border-radius: 4px; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ─── Session State ─────────────────────────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

# ─── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📂 Upload Documents")
    st.markdown("Upload PDFs, TXTs, or DOCX files to chat with.")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "docx", "md"],
        accept_multiple_files=True,
    )

    st.markdown("---")
    model = st.selectbox("Model", ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"], index=0)
    chunk_size = st.slider("Chunk Size", 500, 2000, 1000, step=100)
    top_k = st.slider("Retrieved Chunks (k)", 2, 8, 4)

    if st.button("🚀 Process Documents", use_container_width=True):
        if not uploaded_files:
            st.error("Please upload at least one document.")
        elif not os.getenv("OPENAI_API_KEY"):
            st.error("OPENAI_API_KEY not set in .env file.")
        else:
            with st.spinner("Processing documents..."):
                all_chunks = []
                for uploaded_file in uploaded_files:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=f".{uploaded_file.name.split('.')[-1]}"
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    docs = load_document(tmp_path)
                    chunks = chunk_documents(docs, chunk_size=chunk_size)
                    all_chunks.extend(chunks)
                    os.unlink(tmp_path)

                vsm = VectorStoreManager()
                vsm.build_from_documents(all_chunks)
                vsm.save()

                retriever = vsm.as_retriever(k=top_k)
                st.session_state.chain = build_rag_chain(retriever, model=model)
                st.session_state.documents_loaded = True
                st.session_state.chat_history = []

            st.success(f"✅ {len(all_chunks)} chunks indexed from {len(uploaded_files)} file(s)!")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Upload your documents\n2. Click Process\n3. Ask questions!")

# ─── Main Content ──────────────────────────────────────────────────────────────

st.title("🤖 AI Document Q&A Chatbot")
st.caption("Powered by LangChain · FAISS · OpenAI GPT")

if not st.session_state.documents_loaded:
    st.info("👈 Upload documents in the sidebar and click **Process Documents** to get started.")

    st.markdown("### What can this do?")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📄 Multi-Document**\nChat across multiple PDFs at once")
    with col2:
        st.markdown("**💬 Conversational**\nFollows up on previous questions")
    with col3:
        st.markdown("**🔍 Source Citations**\nShows which page/document the answer came from")
else:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📄 Sources"):
                    st.markdown(f'<div class="source-box">{msg["sources"]}</div>', unsafe_allow_html=True)

    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = ask(st.session_state.chain, question)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("📄 Sources"):
                        st.markdown(
                            f'<div class="source-box">{result["sources"]}</div>',
                            unsafe_allow_html=True,
                        )

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })
