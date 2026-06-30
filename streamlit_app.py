import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    answer_question,
    build_index,
    get_project_paths,
    has_documents,
    load_index,
)


load_dotenv(dotenv_path=Path(__file__).parent / ".env")

PROJECT_DIR = Path(__file__).parent
DATA_DIR, INDEX_PATH = get_project_paths(PROJECT_DIR)


@st.cache_data(show_spinner=False)
def cached_load_index(index_file: str):
    return load_index(Path(index_file))


def reset_cached_index() -> None:
    cached_load_index.clear()


def save_uploaded_files(uploaded_files: list) -> int:
    saved_count = 0
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for uploaded_file in uploaded_files:
        destination = DATA_DIR / uploaded_file.name
        destination.write_bytes(uploaded_file.getbuffer())
        saved_count += 1
    return saved_count


def render_sidebar() -> None:
    st.sidebar.title("RAG Control Panel")
    st.sidebar.write("Upload `.txt`, `.md`, or `.pdf` files here, then build the index.")
    st.sidebar.code(str(DATA_DIR), language=None)

    api_key_loaded = bool(os.getenv("OPENAI_API_KEY", "").strip())
    st.sidebar.caption(f"API key loaded: {'✅ Yes' if api_key_loaded else '❌ No'}")

    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    uploaded_files = st.sidebar.file_uploader(
        "Upload knowledge files",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        saved_count = save_uploaded_files(uploaded_files)
        st.sidebar.success(f"Saved {saved_count} file(s) to the data folder.")

    has_docs = has_documents(DATA_DIR)
    st.sidebar.caption(f"Documents found: {'Yes' if has_docs else 'No'}")
    st.sidebar.caption(f"Index ready: {'Yes' if INDEX_PATH.exists() else 'No'}")

    # List available documents (skip hidden files like .gitkeep)
    if DATA_DIR.exists():
        document_names = sorted(
            path.name for path in DATA_DIR.iterdir()
            if path.is_file() and not path.name.startswith(".")
        )
        if document_names:
            st.sidebar.markdown("**Available documents**")
            for name in document_names:
                st.sidebar.write(f"- {name}")

    if st.sidebar.button("🔄 Build / Refresh Index", use_container_width=True):
        if not has_docs:
            st.sidebar.error("No supported files found in the data folder yet.")
            return

        with st.sidebar:
            with st.spinner("Building index..."):
                try:
                    chunk_count = build_index(DATA_DIR, INDEX_PATH)
                except (ValueError, Exception) as exc:
                    st.sidebar.error(str(exc))
                    return

        reset_cached_index()
        st.session_state["messages"] = []
        st.session_state["index_built_at"] = datetime.now().strftime("%d %b %Y, %I:%M %p")
        st.sidebar.success(f"Indexed {chunk_count} chunks.")

    # Show when index was last built
    if INDEX_PATH.exists():
        if "index_built_at" not in st.session_state:
            mtime = INDEX_PATH.stat().st_mtime
            st.session_state["index_built_at"] = datetime.fromtimestamp(mtime).strftime(
                "%d %b %Y, %I:%M %p"
            )
        st.sidebar.info(f"Index last updated:\n{st.session_state['index_built_at']}")


def render_chat() -> None:
    st.title("RAG Chatbot")
    st.write("Ask questions about the documents in your local knowledge base.")

    if not INDEX_PATH.exists():
        st.info("No index found yet. Use the sidebar to build one after adding documents.")
    else:
        st.success("Index is ready. You can start asking questions.")

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": "Upload documents from the sidebar, build the index, and then start asking questions.",
                "sources": [],
            }
        ]

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources", [])
            if sources:
                with st.expander(f"Sources (Top {len(sources)})"):
                    for source in sources:
                        col1, col2 = st.columns([4, 1])
                        col1.write(f"📄 {source['name']}")
                        if source.get("page"):
                            col2.caption(f"Page {source['page']}")

    if not INDEX_PATH.exists():
        return

    chunks = cached_load_index(str(INDEX_PATH))
    prompt = st.chat_input("Type your question here...")
    if not prompt:
        return

    st.session_state["messages"].append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, matches = answer_question(prompt, chunks)
            except (ValueError, Exception) as exc:
                st.error(str(exc))
                return

        st.markdown(answer)

        # Deduplicate sources by (name, page)
        seen = set()
        sources = []
        for chunk in matches:
            key = (chunk.source, chunk.page)
            if key not in seen:
                seen.add(key)
                sources.append({"name": chunk.source, "page": chunk.page})

        if sources:
            with st.expander(f"Sources (Top {len(matches)})"):
                for source in sources:
                    col1, col2 = st.columns([4, 1])
                    col1.write(f"📄 {source['name']}")
                    if source.get("page"):
                        col2.caption(f"Page {source['page']}")

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )


def main() -> None:
    st.set_page_config(page_title="RAG Chatbot", page_icon="📚", layout="wide")
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()