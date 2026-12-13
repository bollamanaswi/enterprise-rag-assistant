import os

from urllib.parse import quote

import requests
import streamlit as st

from dotenv import load_dotenv


load_dotenv()

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8080"
)


st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide"
)


def check_backend():

    try:

        response = requests.get(
            f"{BACKEND_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json().get(
            "rag_initialized",
            False
        )

    except requests.exceptions.RequestException:

        return False


def get_documents():

    response = requests.get(
        f"{BACKEND_URL}/documents",
        timeout=10
    )

    response.raise_for_status()

    return response.json()


def upload_document(uploaded_file):

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "application/pdf"
        )
    }

    response = requests.post(
        f"{BACKEND_URL}/upload",
        files=files,
        timeout=180
    )

    response.raise_for_status()

    return response.json()


def delete_document(filename):

    encoded_filename = quote(
        filename,
        safe=""
    )

    response = requests.delete(
        f"{BACKEND_URL}/documents/{encoded_filename}",
        timeout=60
    )

    response.raise_for_status()

    return response.json()


def ask_backend(question, top_k, threshold):

    payload = {
        "question": question,
        "top_k": top_k,
        "threshold": threshold
    }

    response = requests.post(
        f"{BACKEND_URL}/ask",
        json=payload,
        timeout=200
    )

    response.raise_for_status()

    return response.json()


def display_sources(sources):

    if not sources:

        return

    with st.expander("View retrieved sources"):

        for index, source in enumerate(
            sources,
            start=1
        ):

            st.markdown(
                f"**Source {index}: {source['source']}**"
            )

            st.caption(
                f"Page: {source['page']} | "
                f"Chunk: {source['chunk_id']} | "
                f"Similarity: {source['score']:.4f}"
            )

            st.write(source["text"])

            st.divider()


def get_error_message(error):

    if error.response is not None:

        try:

            return error.response.json().get(
                "detail",
                str(error)
            )

        except ValueError:

            pass

    return str(error)


if "messages" not in st.session_state:

    st.session_state.messages = []


if "pending_delete" not in st.session_state:

    st.session_state.pending_delete = None


if "notification" not in st.session_state:

    st.session_state.notification = None


if "uploader_version" not in st.session_state:

    st.session_state.uploader_version = 0


backend_online = check_backend()


with st.sidebar:

    st.title("Knowledge Base")

    if backend_online:

        st.success("Backend connected")

    else:

        st.error("Backend unavailable")

    if st.button("Refresh connection"):

        st.rerun()

    if st.session_state.notification:

        st.success(
            st.session_state.notification
        )

        st.session_state.notification = None

    st.divider()

    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        disabled=not backend_online,
        key=f"uploader_{st.session_state.uploader_version}"
    )

    if st.button(
        "Upload and Index",
        disabled=not backend_online or not uploaded_files
    ):

        progress = st.progress(0)

        successful_uploads = 0

        for index, uploaded_file in enumerate(
            uploaded_files
        ):

            try:

                with st.spinner(
                    f"Indexing {uploaded_file.name}..."
                ):

                    result = upload_document(
                        uploaded_file
                    )

                st.success(
                    f"{uploaded_file.name}: "
                    f"{result['chunks_added']} chunks added"
                )

                successful_uploads += 1

            except requests.exceptions.RequestException as error:

                st.error(
                    f"{uploaded_file.name}: "
                    f"{get_error_message(error)}"
                )

            progress.progress(
                (index + 1) / len(uploaded_files)
            )

        if successful_uploads == len(uploaded_files):

            st.session_state.notification = (
                f"{successful_uploads} document(s) "
                "uploaded successfully."
            )

            st.session_state.uploader_version += 1

            st.rerun()

    st.divider()

    st.subheader("Knowledge Base Statistics")

    if backend_online:

        try:

            knowledge_base = get_documents()

            col1, col2 = st.columns(2)

            col1.metric(
                "Documents",
                knowledge_base["total_documents"]
            )

            col2.metric(
                "Chunks",
                knowledge_base["total_chunks"]
            )

            st.caption("Persistent storage enabled")

            st.subheader("Indexed Documents")

            documents = knowledge_base["documents"]

            if not documents:

                st.info("No documents indexed.")

            for document in documents:

                name_col, delete_col = st.columns(
                    [4, 1]
                )

                with name_col:

                    st.write(f"📄 {document}")

                with delete_col:

                    if st.button(
                        "🗑️",
                        key=f"delete_{document}"
                    ):

                        st.session_state.pending_delete = document

                        st.rerun()

            if st.session_state.pending_delete:

                filename = st.session_state.pending_delete

                st.warning(
                    f"Permanently delete {filename}?"
                )

                confirm_col, cancel_col = st.columns(2)

                with confirm_col:

                    if st.button(
                        "Confirm",
                        type="primary"
                    ):

                        try:

                            result = delete_document(
                                filename
                            )

                            st.session_state.notification = (
                                f"{filename} deleted successfully."
                            )

                            st.session_state.pending_delete = None

                            st.session_state.messages = []

                            st.rerun()

                        except requests.exceptions.RequestException as error:

                            st.error(
                                get_error_message(error)
                            )

                with cancel_col:

                    if st.button("Cancel"):

                        st.session_state.pending_delete = None

                        st.rerun()

        except requests.exceptions.RequestException as error:

            st.error(
                get_error_message(error)
            )

    st.divider()

    st.subheader("Retrieval Settings")

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=3
    )

    threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.35,
        step=0.05
    )

    st.divider()

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()

    st.subheader("Technology Stack")

    st.caption("FastAPI")

    st.caption("Streamlit")

    st.caption("FAISS")

    st.caption("Sentence Transformers")

    st.caption("Ollama - Llama 3.2")


st.title("🤖 Enterprise RAG Assistant")

st.caption(
    "AI-powered document intelligence and question answering"
)

st.info(
    "Upload PDF documents and ask questions "
    "based on their contents."
)


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )


question = st.chat_input(
    "Ask a question about your documents...",
    disabled=not backend_online
)


if question and question.strip():

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                response = ask_backend(
                    question,
                    top_k,
                    threshold
                )

            answer = response["answer"]

            sources = response["sources"]

            st.markdown(answer)

            display_sources(sources)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except requests.exceptions.RequestException as error:

            error_message = get_error_message(error)

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Error: {error_message}",
                "sources": []
            })