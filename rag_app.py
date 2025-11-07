# rag_app.py

import streamlit as st
import hashlib
import textwrap
from typing import List, Dict, Any

from config import (
    OPENAI_API_KEY,
    OPENAI_MODEL,
    NEO4J_URI,
    NEO4J_USER,
    NEO4J_PASSWORD,
)
from graph_db import GraphRAGRepository
from pdf_utils import read_pdf_text, chunk_pages

# Optional: OpenAI for generation
use_llm = bool(OPENAI_API_KEY)
if use_llm:
    import openai

    openai.api_key = OPENAI_API_KEY

# ---- APP CONFIG ----
TENANT_ID = "demo_tenant"   # single-tenant demo
TOP_K_RESULTS = 5


@st.cache_resource
def get_repo() -> GraphRAGRepository:
    # Simple: always use config.py values
    return GraphRAGRepository(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)


def compute_doc_id(file_name: str, file_bytes: bytes) -> str:
    """Simple doc_id: hash of file bytes."""
    h = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"DOC_{h}"


def generate_answer(question: str, chunks: List[Dict[str, Any]]) -> str:
    """
    Simple RAG-style prompt: question + top chunks.
    If no OpenAI key, just return concatenated context.
    """
    if not chunks:
        return "No relevant context found in the uploaded documents."

    context_text = ""
    for idx, ch in enumerate(chunks, start=1):
        context_text += (
            f"[Chunk {idx} | Doc {ch['doc_id']} | Page {ch['page_number']}]\n"
            f"{ch['text']}\n\n"
        )

    if not use_llm:
        # fallback: just show context
        wrapped = textwrap.fill(
            "No LLM configured. Here are the most relevant snippets:\n\n"
            + context_text,
            width=100,
        )
        return wrapped

    prompt = f"""
You are a helpful assistant answering questions based only on the context below.

Question:
{question}

Context:
{context_text}

Instructions:
- Use only the given context.
- If the context is not enough, say you are not sure.
- Be concise but clear.
"""

    response = openai.ChatCompletion.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You are a careful document QA assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return response["choices"][0]["message"]["content"].strip()


def main() -> None:
    st.set_page_config(page_title="Graph-only RAG Docs", layout="wide")
    st.title("📚 Graph-Only RAG Docs (PDF + Neo4j + Streamlit)")
    st.caption("Upload PDFs ➜ stored as Document + Chunk in Neo4j ➜ search with graph-only full-text (no vector DB).")

    repo = get_repo()

    col_left, col_right = st.columns([1, 2])

    # ------------ LEFT: PDF Upload & Document List ------------
    with col_left:
        st.subheader("1️⃣ Upload PDF")

        uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
        if uploaded_file is not None:
            file_bytes = uploaded_file.read()
            doc_id = compute_doc_id(uploaded_file.name, file_bytes)

            with st.spinner("Reading PDF and creating chunks..."):
                # Rewind file-like object
                uploaded_file.seek(0)
                pages = read_pdf_text(uploaded_file)
                chunks = chunk_pages(pages, max_chars=800, overlap=100)

            st.write(f"Extracted **{len(chunks)}** chunks from **{len(pages)}** pages.")

            if st.button("Save to Neo4j", type="primary"):
                with st.spinner("Saving document and chunks to graph DB..."):
                    repo.upsert_document_with_chunks(
                        tenant_id=TENANT_ID,
                        doc_id=doc_id,
                        title=uploaded_file.name,
                        file_name=uploaded_file.name,
                        text_chunks=chunks,
                    )
                st.success(f"Saved as Document ID: `{doc_id}`")

        st.markdown("---")

        st.subheader("📄 Ingested Documents")
        docs = repo.list_documents(TENANT_ID)
        if not docs:
            st.info("No documents ingested yet.")
        else:
            for d in docs:
                st.markdown(
                    f"- **{d['title']}**  "
                    f"`{d['doc_id']}`  "
                    f"*(file: {d['file_name']})*"
                )

    # ------------ RIGHT: Question Answering ------------
    with col_right:
        st.subheader("2️⃣ Ask a Question")

        question = st.text_input(
            "Ask something about your PDF documents:",
            placeholder="e.g., What is the data retention policy for user data?",
        )

        # Optional: filter by document
        docs = repo.list_documents(TENANT_ID)
        doc_options = ["All documents"] + [
            f"{d['title']} ({d['doc_id']})" for d in docs
        ]
        doc_choice = st.selectbox("Limit search to:", options=doc_options)

        if doc_choice == "All documents":
            doc_id_filter = None
        else:
            # Extract doc_id from string "title (DOC_xxx)"
            doc_id_filter = doc_choice.split("(")[-1].rstrip(")")

        top_k = st.slider("Top K chunks to retrieve", 1, 10, TOP_K_RESULTS)

        if st.button("Search & Answer", type="primary") and question.strip():
            with st.spinner("Searching chunks in Neo4j..."):
                results = repo.search_chunks(
                    tenant_id=TENANT_ID,
                    query=question,
                    top_k=top_k,
                    doc_id_filter=doc_id_filter,
                )

            if not results:
                st.warning("No matching chunks found.")
                return

            chunks: List[Dict[str, Any]] = []
            for r in results:
                chunks.append(
                    {
                        "doc_id": r["doc_id"],
                        "title": r["title"],
                        "chunk_id": r["chunk_id"],
                        "page_number": r["page_number"],
                        "text": r["text"],
                        "score": r["score"],
                    }
                )

            answer = generate_answer(question, chunks)
            st.markdown("### 🧠 Answer")
            st.write(answer)

            st.markdown("---")
            st.markdown("### 🔍 Retrieved Chunks")
            for ch in chunks:
                st.markdown(
                    f"**Doc:** {ch['title']}  \n"
                    f"**Doc ID:** `{ch['doc_id']}` | **Chunk ID:** `{ch['chunk_id']}` | "
                    f"**Page:** {ch['page_number']} | **Score:** {ch['score']:.3f}"
                )
                st.code(ch["text"], language="markdown")
                st.markdown("---")


if __name__ == "__main__":
    main()
