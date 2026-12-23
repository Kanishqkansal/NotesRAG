import streamlit as st
import hashlib
import requests
import redis

from pathlib import Path

from storage import load_or_create_index, get_document_id
from retriever import HybridRetriever
from generator import generate_answer
from query_rewriter import rewrite_query
from memory import save_message, get_history
from relevance import retrieve_with_relevance_check


st.set_page_config(
    page_title="NotesRAG",
    page_icon="📚",
    layout="wide"
)

st.title("NotesRAG")
st.subheader("Chat with your documents")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "history" not in st.session_state:
    st.session_state.history = []


# Sidebar
st.sidebar.title("Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

session_name = st.sidebar.text_input(
    "Session name",
    value="default"
).strip()

mode = st.sidebar.selectbox(
    "Retrieval mode",
    ["hybrid", "dense", "bm25"]
)


def display_sources(results):

    if results:

        with st.expander("Retrieved sources"):

            seen_sources = set()

            for result in results:

                source = result.get("source", "Unknown")
                page = result.get("page", "Unknown")
                section = result.get("section", "General")
                text = result.get("text", "")

                source_key = (source, page, section, text)

                if source_key in seen_sources:
                    continue

                st.markdown(
                    f"**Page {page} — {section}**"
                )

                st.caption(Path(source).name)
                st.write(text)
                st.divider()

                seen_sources.add(source_key)


if uploaded_file is not None and session_name:

    file_bytes = uploaded_file.getvalue()

    document_id = hashlib.sha256(file_bytes).hexdigest()

    upload_dir = Path("uploads") / document_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(uploaded_file.name).name
    pdf_path = upload_dir / filename

    # Process document
    if (
        st.session_state.get("loaded_file") != str(pdf_path)
        or "index" not in st.session_state
    ):

        pdf_path.write_bytes(file_bytes)

        with st.spinner("Processing document..."):

            index, chunks = load_or_create_index(str(pdf_path))

            st.session_state.index = index

            st.session_state.retriever = HybridRetriever(
                index,
                chunks
            )

            st.session_state.loaded_file = str(pdf_path)
            st.session_state.chunk_count = len(chunks)

    # Create document-specific Redis session
    session_id = (
        f"{get_document_id(str(pdf_path))}:{session_name}"
    )

    # Recover previous conversations
    if st.session_state.get("current_session") != session_id:

        try:

            history = get_history(
                session_id,
                limit=100
            )

        except redis.exceptions.RedisError as e:

            st.error(f"Redis connection failed: {e}")
            st.stop()

        st.session_state.history = history
        st.session_state.messages = []

        for message in history:

            st.session_state.messages.append({
                "role": "user",
                "content": message["question"]
            })

            st.session_state.messages.append({
                "role": "assistant",
                "content": message["answer"],
                "sources": []
            })

        st.session_state.current_session = session_id

    # Sidebar information
    st.sidebar.success("Document ready")
    st.sidebar.success("Redis session loaded")

    st.sidebar.metric(
        "Total chunks",
        st.session_state.chunk_count
    )

    st.sidebar.info("Relevance filtering enabled")

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                if "similarity" in message:

                    st.caption(
                        f"Semantic similarity: "
                        f"{message['similarity']:.4f}"
                    )

                display_sources(
                    message.get("sources", [])
                )

    # User input
    question = st.chat_input(
        "Ask your document a question"
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                history = st.session_state.history[-3:]

                # Rewrite follow-up question
                with st.spinner("Understanding question..."):

                    search_query = rewrite_query(
                        question,
                        history
                    )

                # Relevance filter and retrieval
                with st.spinner("Searching document..."):

                    results, similarity = (
                        retrieve_with_relevance_check(
                            st.session_state.index,
                            st.session_state.retriever,
                            search_query,
                            k=4,
                            mode=mode
                        )
                    )

                if results:

                    with st.spinner("Generating answer..."):

                        answer = generate_answer(
                        question,
                        results,
                        history,
                        search_query=search_query
                        )

                else:

                    # Returns fallback without calling Ollama
                    answer = generate_answer(
                        question,
                        [],
                        history
                    )

                # Display answer
                st.markdown(answer)

                st.caption(
                    f"Semantic similarity: {similarity:.4f}"
                )

                if not results:

                    st.caption(
                        "Question rejected by relevance filter."
                    )

                display_sources(results)

                # Save frontend conversation
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": results,
                    "similarity": similarity
                })

                st.session_state.history.append({
                    "question": question,
                    "answer": answer
                })

                # Save to Redis
                try:

                    save_message(
                        session_id,
                        question,
                        answer
                    )

                except redis.exceptions.RedisError as e:

                    st.warning(
                        f"Conversation could not be saved: {e}"
                    )

            except requests.exceptions.RequestException as e:

                st.error(f"Ollama request failed: {e}")

else:

    st.info(
        "Upload a PDF and enter a session name to get started."
    )