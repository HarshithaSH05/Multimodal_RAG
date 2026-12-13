import base64
import hashlib
import html

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from config import CHUNK_OVERLAP, CHUNK_SIZE
from rag.chunking import chunk_text
from rag.llm import generate_response
from rag.retriever import VectorStore, get_embedder, retrieve_records
from utils.file_loader import load_file

load_dotenv()

st.set_page_config(page_title="InsightForge", page_icon="📚", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --accent: #72e0c2; --violet: #b6a5ff; --ink: #f3f5f8; --muted: #a3adbb; --line: rgba(255,255,255,.09); }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background:radial-gradient(ellipse 68rem 52rem at 2% 8%,rgba(25,157,151,.3),transparent 68%),radial-gradient(ellipse 58rem 48rem at 98% 16%,rgba(119,86,194,.3),transparent 68%),radial-gradient(ellipse 54rem 42rem at 62% 100%,rgba(183,91,135,.2),transparent 70%),linear-gradient(135deg,#101a27 0%,#121a25 46%,#171626 100%) !important; background-attachment:fixed !important; color:var(--ink); }
    [data-testid="stAppViewContainer"] { background:radial-gradient(ellipse 68rem 52rem at 2% 8%,rgba(25,157,151,.3),transparent 68%),radial-gradient(ellipse 58rem 48rem at 98% 16%,rgba(119,86,194,.3),transparent 68%),radial-gradient(ellipse 54rem 42rem at 62% 100%,rgba(183,91,135,.2),transparent 70%),linear-gradient(135deg,#101a27 0%,#121a25 46%,#171626 100%) !important; background-attachment:fixed !important; }
    .main { background:transparent !important; }
    .block-container { max-width: 1080px; padding-top: 2.2rem; padding-bottom: 3rem; }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#131a24,#11151d 42%); border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color:#e3e8ee !important; }
    .brand { font: 800 1rem Manrope, sans-serif; letter-spacing: -.04em; color: #f7f8fa; margin-bottom: 1.6rem; }
    .brand-mark { display:inline-grid; place-items:center; width:28px; height:28px; margin-right:8px; border-radius:9px; background:var(--accent); color:#101712; }
    .hero { position:relative; overflow:hidden; padding:1.8rem 2rem; border:1px solid rgba(255,255,255,.12); border-radius:22px; background:linear-gradient(112deg,#182a3d 0%,#17373b 56%,#28243f 100%); margin-bottom:1.4rem; box-shadow:0 18px 50px rgba(0,0,0,.18); }
    .hero:before { content:''; position:absolute; left:0; top:18%; bottom:18%; width:3px; background:linear-gradient(180deg,var(--accent),var(--violet)); border-radius:0 4px 4px 0; }
    .hero:after { content:''; position:absolute; width:190px; height:190px; right:-55px; top:-90px; border:1px solid rgba(114,224,194,.25); border-radius:50%; box-shadow:0 0 0 24px rgba(114,224,194,.035),0 0 0 50px rgba(182,165,255,.035); }
    .eyebrow { color:var(--accent); font-size:.68rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
    .hero h1 { font:700 clamp(2rem,4vw,2.8rem)/1.1 Manrope,sans-serif; letter-spacing:-.055em; margin:.55rem 0 .45rem; color:#f8f9fb; }
    .hero p { color:#b2bac5; max-width:620px; font-size:.95rem; line-height:1.6; margin:0; }
    .stButton > button { min-height:2.65rem; border-radius:11px; border:1px solid rgba(255,255,255,.1); background:linear-gradient(135deg,#1b2430,#191f2a); color:#e8ebef; font-weight:600; transition:all .18s ease; }
    .stButton > button:hover { border-color:rgba(114,224,194,.6); background:#202c36; color:var(--accent); transform:translateY(-1px); }
    .stButton > button[kind="primary"] { background:linear-gradient(110deg,#72e0c2,#a5e8c3); border:0; color:#10211d; box-shadow:0 5px 18px rgba(114,224,194,.14); }
    .stButton > button[kind="primary"]:hover { background:linear-gradient(110deg,#8cebd1,#b5efce); color:#10211d; }
    [data-testid="stFileUploader"] { border:1px dashed rgba(255,255,255,.2); border-radius:13px; background:rgba(255,255,255,.025) !important; padding:.45rem; }
    [data-testid="stFileUploaderDropzone"] { background:#18212d !important; border:1px dashed rgba(114,224,194,.35) !important; border-radius:10px !important; }
    [data-testid="stFileUploaderDropzone"] p { color:#c3ccd6 !important; }
    [data-testid="stFileUploaderDropzone"] button { background:#263342 !important; color:#f0f3f6 !important; border:1px solid rgba(255,255,255,.12) !important; }
    [data-testid="stChatMessage"] { position:relative !important; border:1px solid rgba(255,255,255,.09) !important; border-radius:16px !important; background:#171d27 !important; padding:.7rem 1rem !important; }
    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"], [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { background:transparent !important; color:#e5eaf0 !important; }
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color:#e5eaf0 !important; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { background:linear-gradient(110deg,#172a35,#192330) !important; border-color:rgba(114,224,194,.23) !important; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) { background:linear-gradient(110deg,#181d29,#1a1c2b) !important; border-color:rgba(182,165,255,.18) !important; }
    [data-testid="stChatMessage"] [class*="st-key-edit_question_"] { position:absolute !important; top:7px; right:48px; z-index:12; width:36px !important; opacity:0; pointer-events:none; transition:opacity .15s ease; }
    [data-testid="stChatMessage"] [class*="st-key-edit_question_"] button { width:34px !important; min-height:32px !important; height:32px !important; padding:0 !important; border-radius:9px !important; }
    [data-testid="stChatMessage"]:hover [class*="st-key-edit_question_"] { opacity:1; pointer-events:auto; }
    [data-testid="stChatMessage"] [data-testid="stElementContainer"]:has(iframe) { position:absolute !important; top:7px; right:7px; z-index:12; width:38px !important; height:36px !important; opacity:0; pointer-events:none; transition:opacity .15s ease; }
    [data-testid="stChatMessage"] [data-testid="stElementContainer"]:has(iframe) iframe { width:38px !important; height:36px !important; border:0 !important; }
    [data-testid="stChatMessage"]:hover [data-testid="stElementContainer"]:has(iframe) { opacity:1; pointer-events:auto; }
    @media (hover:none) {
      [data-testid="stChatMessage"] [class*="st-key-edit_question_"],
      [data-testid="stChatMessage"] [data-testid="stElementContainer"]:has(iframe) { opacity:1; pointer-events:auto; }
    }
    [data-testid="stBottom"] { background:linear-gradient(180deg,rgba(16,23,34,0),rgba(16,23,34,.94) 30%) !important; }
    [data-testid="stBottom"] > div, [data-testid="stBottom"] [data-testid="stBottomBlockContainer"] { background:transparent !important; }
    [data-testid="stBottom"] [data-testid="stChatInput"] { background:#171d27 !important; border:1px solid rgba(114,224,194,.3) !important; border-radius:16px !important; box-shadow:0 8px 30px rgba(0,0,0,.24); }
    [data-testid="stChatInput"] { background:#171d27 !important; border:1px solid rgba(255,255,255,.15) !important; border-radius:16px !important; }
    [data-testid="stChatInput"] textarea { background:transparent !important; color:#eef2f6 !important; }
    [data-testid="stChatInput"] textarea::placeholder { color:#8792a1 !important; }
    [data-testid="stChatInput"] button { color:var(--accent) !important; }
    .empty-state { text-align:center; padding:2.1rem 1rem 1.4rem; border:1px solid rgba(255,255,255,.1); border-radius:18px; background:radial-gradient(ellipse at 50% 0%,rgba(114,224,194,.08),transparent 65%),rgba(255,255,255,.025); margin:1.1rem 0; }
    .empty-icon { width:46px; height:46px; display:grid; place-items:center; border-radius:15px; margin:0 auto .8rem; color:var(--accent); background:linear-gradient(135deg,rgba(114,224,194,.16),rgba(182,165,255,.16)); font-size:1.35rem; }
    .empty-title { color:#f0f2f4; font:700 1.15rem Manrope,sans-serif; margin-bottom:.3rem; }
    .empty-copy { color:var(--muted); font-size:.86rem; }
    .evidence { border-left:2px solid var(--accent); padding:.25rem 0 .25rem .85rem; margin:.75rem 0; color:#d4d8df; line-height:1.55; font-size:.9rem; }
    .evidence-label { color:#9ca5b1; font-size:.76rem; margin-bottom:.3rem; }
    .doc-row { padding:.6rem .7rem; margin:.35rem 0; border:1px solid rgba(255,255,255,.07); border-left:2px solid rgba(114,224,194,.58); border-radius:10px; background:linear-gradient(100deg,rgba(114,224,194,.045),rgba(255,255,255,.018)); color:#d6dbe2; font-size:.82rem; overflow-wrap:anywhere; }
    hr { border-color:var(--line)!important; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents" not in st.session_state:
    st.session_state.documents = {}
if "indexed_hashes" not in st.session_state:
    st.session_state.indexed_hashes = set()
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "search_history" not in st.session_state:
    prior_searches = []
    messages = st.session_state.messages
    for index, message in enumerate(messages[:-1]):
        next_message = messages[index + 1]
        if message.get("role") == "user" and next_message.get("role") == "assistant":
            prior_searches.append(
                {
                    "id": len(prior_searches),
                    "question": message.get("content", ""),
                    "answer": next_message.get("content", ""),
                    "evidence": next_message.get("evidence", []),
                }
            )
    st.session_state.search_history = prior_searches[-30:]
if "search_history_next_id" not in st.session_state:
    st.session_state.search_history_next_id = max(
        (entry["id"] for entry in st.session_state.search_history), default=-1
    ) + 1
if "history_selection" not in st.session_state:
    st.session_state.history_selection = None
if "editing_message_index" not in st.session_state:
    st.session_state.editing_message_index = None

vector_store = st.session_state.vector_store


def make_context(records):
    return "\n\n".join(
        f"[{record['metadata'].get('source', 'Document')} · passage {record['metadata'].get('chunk', '?')}]\n{record['text']}"
        for record in records
    )


def render_copy_action(text):
    encoded_text = base64.b64encode(text.encode("utf-8")).decode("ascii")
    components.html(
        f"""<!doctype html>
        <html><head><style>
          html,body{{margin:0;background:transparent;overflow:hidden}}
          button{{width:34px;height:32px;border:1px solid rgba(255,255,255,.12);border-radius:9px;
            background:#222c39;color:#dfe8ee;font:16px sans-serif;cursor:pointer}}
          button:hover{{color:#72e0c2;border-color:#72e0c2;background:#263743}}
        </style></head><body>
          <button title="Copy message" aria-label="Copy message" onclick="copyText()">⧉</button>
          <script>
            const encoded = "{encoded_text}";
            const binary = atob(encoded);
            const bytes = Uint8Array.from(binary, char => char.charCodeAt(0));
            const value = new TextDecoder().decode(bytes);
            async function copyText() {{
              const button = document.querySelector('button');
              try {{
                await navigator.clipboard.writeText(value);
              }} catch (error) {{
                const field = document.createElement('textarea');
                field.value = value;
                document.body.appendChild(field);
                field.select();
                document.execCommand('copy');
                field.remove();
              }}
              button.textContent = '✓';
              setTimeout(() => button.textContent = '⧉', 1000);
            }}
          </script>
        </body></html>""",
        height=36,
        width=38,
        scrolling=False,
    )


def index_upload(upload):
    fingerprint = hashlib.sha256(upload.getvalue()).hexdigest()
    source_key = (upload.name, fingerprint)
    if source_key in st.session_state.indexed_hashes:
        return False

    text = load_file(upload).strip()
    if not text:
        if upload.name in st.session_state.documents:
            vector_store.remove_source(upload.name)
            st.session_state.indexed_hashes = {
                item for item in st.session_state.indexed_hashes if item[0] != upload.name
            }
        st.session_state.documents[upload.name] = {"chunks": 0, "status": "No text found"}
        return False

    chunks = [chunk for chunk in chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) if chunk.strip()]
    vectors = get_embedder().encode(chunks).astype("float32")
    metadata = [{"source": upload.name, "chunk": index + 1} for index in range(len(chunks))]

    if upload.name in st.session_state.documents:
        vector_store.remove_source(upload.name)
        st.session_state.indexed_hashes = {
            item for item in st.session_state.indexed_hashes if item[0] != upload.name
        }

    vector_store.add(vectors, chunks, metadata)
    st.session_state.indexed_hashes.add(source_key)
    st.session_state.documents[upload.name] = {"chunks": len(chunks), "status": "Indexed"}
    return True


def answer_request(question, mode="answer"):
    st.session_state.history_selection = None
    st.session_state.editing_message_index = None
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Searching your documents…"):
        try:
            records = retrieve_records(question, store=vector_store)
            answer = generate_response(question, make_context(records), mode=mode)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "evidence": records}
            )
            history_id = st.session_state.search_history_next_id
            st.session_state.search_history_next_id += 1
            st.session_state.search_history.append(
                {
                    "id": history_id,
                    "question": question,
                    "answer": answer,
                    "evidence": records,
                }
            )
            st.session_state.search_history = st.session_state.search_history[-30:]
        except Exception as error:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"I couldn't complete that request: {error}", "evidence": []}
            )


with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">✳</span>InsightForge</div>', unsafe_allow_html=True)
    st.subheader("Your library")
    uploads = st.file_uploader(
        "Add PDF, text, Markdown, DOCX, or CSV files",
        type=["pdf", "txt", "md", "docx", "csv"],
        accept_multiple_files=True,
    )
    if uploads:
        added = 0
        for upload in uploads:
            try:
                added += index_upload(upload)
            except Exception as error:
                st.error(f"Could not read {upload.name}: {error}")
        if added:
            st.success(f"Added {added} document{'s' if added != 1 else ''}.")

    if st.session_state.documents:
        st.caption(f"{len(st.session_state.documents)} document{'s' if len(st.session_state.documents) != 1 else ''} · {vector_store.index.ntotal} passages")
        for name, info in st.session_state.documents.items():
            st.markdown(
                f'<div class="doc-row">{html.escape(name)}<br><span style="color:#929ba8;font-size:.74rem">{info["chunks"]} passages</span></div>',
                unsafe_allow_html=True,
            )
        st.divider()
        if st.button("Clear library", use_container_width=True):
            vector_store.clear()
            st.session_state.documents = {}
            st.session_state.indexed_hashes = set()
            st.session_state.messages = []
            st.session_state.search_history = []
            st.session_state.history_selection = None
            st.session_state.editing_message_index = None
            st.rerun()

    if st.session_state.search_history:
        st.divider()
        with st.expander(f"Recent searches · {len(st.session_state.search_history)}", expanded=False):
            for entry in reversed(st.session_state.search_history):
                label = " ".join(entry["question"].split())
                if len(label) > 42:
                    label = label[:39] + "..."
                if st.button(label, key=f"history_{entry['id']}", use_container_width=True):
                    st.session_state.history_selection = entry["id"]
                    st.rerun()
            if st.button("Clear search history", key="clear_search_history", use_container_width=True):
                st.session_state.search_history = []
                st.session_state.history_selection = None
                st.rerun()

    if st.session_state.messages and st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.history_selection = None
        st.session_state.editing_message_index = None
        st.rerun()

st.markdown(
    '<div class="hero"><div class="eyebrow">Your personal research space</div><h1>Find the signal<br>in your documents.</h1><p>Ask a question, get an answer grounded in your files, and open the source passages whenever you want to check the details.</p></div>',
    unsafe_allow_html=True,
)

has_documents = vector_store.index.ntotal > 0
if has_documents:
    action_cols = st.columns([1, 3.7])
    with action_cols[0]:
        if st.button("Summarize library", type="primary", use_container_width=True):
            answer_request(
                "Summarize the key themes, findings, and caveats across my documents.",
                mode="brief",
            )
            st.rerun()

if not st.session_state.messages and has_documents and not st.session_state.history_selection:
    st.markdown(
        '<div class="empty-state"><div class="empty-icon">✳</div><div class="empty-title">Your library is ready</div><div class="empty-copy">Start with a question, or try one of these.</div></div>',
        unsafe_allow_html=True,
    )
    prompts = [
        "What are the main takeaways?",
        "What risks or open questions are mentioned?",
        "Explain the central idea simply",
    ]
    prompt_cols = st.columns(3)
    for index, prompt in enumerate(prompts):
        if prompt_cols[index].button(prompt, key=f"suggestion_{index}", use_container_width=True):
            answer_request(prompt)
            st.rerun()
elif not has_documents and not st.session_state.messages and not st.session_state.history_selection:
    st.markdown(
        '<div class="empty-state"><div class="empty-icon">↑</div><div class="empty-title">Start with a document</div><div class="empty-copy">Add a PDF, report, or set of notes from the sidebar. Your files stay in this session.</div></div>',
        unsafe_allow_html=True,
    )

selected_search = next(
    (
        item for item in st.session_state.search_history
        if item["id"] == st.session_state.history_selection
    ),
    None,
)

if selected_search:
    history_header, history_action = st.columns([4, 1])
    with history_header:
        st.caption("SAVED SEARCH")
    with history_action:
        if st.button("Back to chat", use_container_width=True):
            st.session_state.history_selection = None
            st.rerun()
    with st.chat_message("user"):
        st.markdown(selected_search["question"])
        render_copy_action(selected_search["question"])
    with st.chat_message("assistant"):
        st.markdown(selected_search["answer"])
        render_copy_action(selected_search["answer"])
        if selected_search["evidence"]:
            with st.expander("View source passages"):
                for record in selected_search["evidence"]:
                    metadata = record["metadata"]
                    st.markdown(
                        f"<div class='evidence'><div class='evidence-label'>{html.escape(metadata.get('source', 'Document'))} · passage {metadata.get('chunk', '?')}</div>{html.escape(record['text'])}</div>",
                        unsafe_allow_html=True,
                    )
else:
    for message_index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user" and st.session_state.editing_message_index == message_index:
                with st.form(key=f"edit_question_form_{message_index}"):
                    edited_question = st.text_area(
                        "Edit your question",
                        value=message["content"],
                        key=f"edited_question_text_{message_index}",
                        label_visibility="collapsed",
                    )
                    save_col, cancel_col = st.columns(2)
                    save_edit = save_col.form_submit_button("Save and resend", type="primary")
                    cancel_edit = cancel_col.form_submit_button("Cancel")
                if save_edit:
                    if edited_question.strip():
                        st.session_state.messages = st.session_state.messages[:message_index]
                        answer_request(edited_question.strip())
                        st.rerun()
                    else:
                        st.warning("Enter a question before resending.")
                if cancel_edit:
                    st.session_state.editing_message_index = None
                    st.rerun()
            else:
                st.markdown(message["content"])
                if message["role"] == "user":
                    if st.button(
                        "✎",
                        key=f"edit_question_{message_index}",
                        help="Edit and resend this question",
                    ):
                        st.session_state.editing_message_index = message_index
                        st.rerun()
                render_copy_action(message["content"])
            if message.get("evidence"):
                with st.expander("View source passages"):
                    for record in message["evidence"]:
                        metadata = record["metadata"]
                        st.markdown(
                            f"<div class='evidence'><div class='evidence-label'>{html.escape(metadata.get('source', 'Document'))} · passage {metadata.get('chunk', '?')}</div>{html.escape(record['text'])}</div>",
                            unsafe_allow_html=True,
                        )

question = st.chat_input(
    "Ask something about your documents…",
    disabled=not has_documents,
)
if question:
    answer_request(question)
    st.rerun()
