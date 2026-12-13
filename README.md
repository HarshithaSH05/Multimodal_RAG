# InsightForge

InsightForge lets you ask questions about your own documents and inspect the passages used to answer them.

## Run locally

1. Use Python 3.10+ and install dependencies with `pip install -r requirements.txt`.
2. Set `GEMINI_API_KEY` in your environment.
3. Start the app with `streamlit run app.py`.

Upload PDF, TXT, Markdown, DOCX, or CSV files in the sidebar. Documents and recent search history are kept in memory for the current session; use the sidebar to reopen a previous search and its evidence.

## Structure

- `app.py` — Streamlit chat interface
- `rag/` — chunking, embeddings, retrieval, and answer generation
- `utils/` — document text extraction
- `config.py` — embedding model and chunking defaults

[Open InsightForge](https://multimodalrag-cdsssv7v4rfr5r3u8nbw7y.streamlit.app/)
