import os
import sys

# ✅ Correct path fix for Streamlit Cloud
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import streamlit as st
import time
import numpy as np

from rag.retriever import retrieve_documents, vector_store, embedder
from rag.llm import generate_response
from utils.file_loader import load_file
from rag.chunking import chunk_text


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="InsightForge AI",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.title("🚀 InsightForge AI")
    st.caption("ChatGPT-style AI + RAG")

    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "txt", "docx", "csv"],
        accept_multiple_files=True
    )

    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = set()

    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.indexed_files:
                content = load_file(file)
                chunks = chunk_text(content)
                embeddings = embedder.encode(chunks).astype("float32")
                vector_store.add(embeddings, chunks)
                st.session_state.indexed_files.add(file.name)
        st.success(f"{len(uploaded_files)} document(s) uploaded & indexed")

    st.markdown("---")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------
# MAIN CHAT UI
# --------------------------------------------------
st.title("💬 AI Chat Assistant")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------
user_input = st.chat_input("Ask anything...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start_time = time.time()

            if vector_store.index.ntotal > 0:
                context = retrieve_documents(user_input)
                with st.expander("See retrieved context"):
                    st.write(context)
                response = generate_response(user_input, context)
            else:
                response = generate_response(user_input, context=None)

            latency = round(time.time() - start_time, 2)

            placeholder = st.empty()
            full_response = ""

            for word in response.split():
                full_response += word + " "
                time.sleep(0.02)
                placeholder.markdown(full_response)

            st.caption(f"⏱ {latency}s")

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )
