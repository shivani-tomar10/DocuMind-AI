
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv


# ================================================
# PAGE CONFIGURATION
# ================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.services import DocumentServiceError, ask_document, upload_document


# ================================================
# SESSION STATE
# ================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_documents" not in st.session_state:
    st.session_state.uploaded_documents = []

if "selected_document" not in st.session_state:
    st.session_state.selected_document = None


# ================================================
# CHAT RESET CALLBACK
# ================================================

def clear_chat_on_document_change():

    st.session_state.messages = []


# ================================================
# CUSTOM STYLING
# ================================================

st.markdown("""
<style>

.main-title {
    font-size: 38px;
    font-weight: 700;
}

.subtitle {
    color: #888888;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# ================================================
# HEADER
# ================================================

st.markdown(
    '<div class="main-title">📚 DocuMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your Intelligent Multi-PDF Research Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ================================================
# SIDEBAR - DOCUMENT MANAGER
# ================================================

with st.sidebar:

    st.header("📄 Document Manager")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple PDF documents."
    )

    if st.button(
        "Upload Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please select at least one PDF.")

        else:

            successful_uploads = 0

            progress = st.progress(0)

            for index, uploaded_file in enumerate(uploaded_files):

                try:
                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):
                        result = upload_document(
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                        )

                    filename = result["filename"]
                    st.success(f"Uploaded: {filename}")
                    if filename not in st.session_state.uploaded_documents:
                        st.session_state.uploaded_documents.append(filename)
                    successful_uploads += 1
                except DocumentServiceError as error:
                    st.error(
                        f"{uploaded_file.name}: {error.detail}"
                    )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            if successful_uploads:

                st.success(
                    f"{successful_uploads} document(s) "
                    "processed successfully!"
                )

                st.rerun()

    st.divider()


    # ============================================
    # SELECT PDF DOCUMENT
    # ============================================

    st.subheader("📚 Select a PDF")

    if st.session_state.uploaded_documents:

        document_options = sorted(
            st.session_state.uploaded_documents
        )

        # Keep the selected document valid.
        if (
            st.session_state.selected_document
            not in document_options
        ):

            st.session_state.selected_document = (
                document_options[0]
            )

        selected_document = st.selectbox(
            "Choose a document before asking questions",
            options=document_options,
            key="selected_document",
            on_change=clear_chat_on_document_change
        )

        st.success(
            f"Selected: {selected_document}"
        )

    else:

        st.session_state.selected_document = None

        st.info(
            "Upload at least one PDF to start chatting."
        )

    st.divider()


    # ============================================
    # UPLOADED DOCUMENTS
    # ============================================

    st.subheader("📄 Uploaded Documents")

    if st.session_state.uploaded_documents:

        for document in sorted(
            st.session_state.uploaded_documents
        ):

            if document == st.session_state.selected_document:

                st.markdown(f"✅ **{document}**")

            else:

                st.write(f"📄 {document}")

    else:

        st.caption("No documents uploaded in this session yet.")

    st.divider()


    # ============================================
    # CLEAR CHAT
    # ============================================

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.caption("Powered by Streamlit • ChromaDB • Gemini")


# ================================================
# MAIN CHAT INTERFACE
# ================================================

st.subheader("💬 Chat with Your Selected Document")

if st.session_state.selected_document:

    st.caption(
        f"Currently chatting with: "
        f"{st.session_state.selected_document}"
    )

else:

    st.warning(
        "Please upload and select a PDF before asking questions."
    )


# ================================================
# DISPLAY CHAT HISTORY
# ================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander("📌 View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"📄 {source['source']} "
                        f"| Page {source['page_number']}"
                    )


# ================================================
# CHAT INPUT
# ================================================

question = st.chat_input(
    "Ask something about your selected PDF...",
    disabled=not st.session_state.selected_document
)


# ================================================
# PROCESS QUESTION
# ================================================

if question:

    selected_document = st.session_state.selected_document

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            f"Searching {selected_document} and generating answer..."
        ):

            try:
                result = ask_document(
                    question,
                    selected_document,
                )

                answer = result["answer"]
                sources = result.get("sources", [])
                st.markdown(answer)
                if sources:
                    with st.expander("📌 View Sources"):
                        for source in sources:
                            st.write(
                                f"📄 {source['source']} "
                                f"| Page {source['page_number']}"
                            )
                else:
                    st.info("No source metadata was returned.")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except DocumentServiceError as error:
                st.error(error.detail)
