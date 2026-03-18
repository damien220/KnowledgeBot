"""
Knowledge Bot - Streamlit Web Interface

A RAG-powered team knowledge management application.
Upload documents, ask questions, and get AI-powered answers with citations.
"""

import streamlit as st
from datetime import datetime
from typing import Optional, List, Dict, Any
import uuid
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui.api_client import get_client, ConnectionStatus, HealthStatus
from ui.components import (
    render_status_panel,
    render_chat_message,
    render_citations,
    render_document_card,
    render_empty_state,
    render_error_message,
    render_success_message,
    render_info_box,
)


# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Knowledge Bot",
    page_icon="brain",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark theme and styling
st.markdown("""
<style>
    /* Dark theme adjustments */
    .stApp {
        background-color: #0e1117;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #1e1e1e;
    }
    ::-webkit-scrollbar-thumb {
        background: #444;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #555;
    }

    /* Chat container styling */
    .chat-container {
        max-height: 500px;
        overflow-y: auto;
        padding: 10px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        background-color: #1e1e1e;
        border-radius: 4px;
    }

    /* Button styling */
    .stButton > button {
        border-radius: 8px;
    }

    /* File uploader */
    .stFileUploader > div > div {
        background-color: #1e1e1e;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Session State Initialization
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]

    if "user_id" not in st.session_state:
        st.session_state.user_id = f"user_{uuid.uuid4().hex[:6]}"

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "conversation_history" not in st.session_state:
        # Placeholder for future conversation persistence
        st.session_state.conversation_history = []

    if "api_base_url" not in st.session_state:
        st.session_state.api_base_url = os.getenv("API_BASE_URL", "http://localhost:8000")

    if "selected_theme" not in st.session_state:
        st.session_state.selected_theme = "general"

    if "last_health_check" not in st.session_state:
        st.session_state.last_health_check = None

    if "health_status" not in st.session_state:
        st.session_state.health_status = None


init_session_state()


# =============================================================================
# API Client
# =============================================================================

def get_api_client():
    """Get the API client with current base URL."""
    return get_client(st.session_state.api_base_url)


def refresh_health_status():
    """Refresh the health status of all services."""
    client = get_api_client()
    st.session_state.health_status = client.check_health()
    st.session_state.last_health_check = datetime.now()


# =============================================================================
# Sidebar - Status & Settings
# =============================================================================

def render_sidebar():
    """Render the sidebar with status indicators and settings."""
    with st.sidebar:
        st.markdown("## Knowledge Bot")
        st.markdown("---")

        # Refresh health status
        if st.button("Refresh Status", use_container_width=True):
            refresh_health_status()

        # Auto-refresh on first load
        if st.session_state.health_status is None:
            refresh_health_status()

        # Status Panel with Traffic Lights
        st.markdown("### System Status")

        health = st.session_state.health_status
        if health:
            render_status_panel(
                api_status=health.api_status.status.value,
                mcp_status=health.mcp_status.status.value,
                llm_status=health.llm_status.status.value,
                api_message=health.api_status.message,
                mcp_message=health.mcp_status.message,
                llm_message=health.llm_status.message
            )

            # Last check time
            if st.session_state.last_health_check:
                st.caption(f"Last checked: {st.session_state.last_health_check.strftime('%H:%M:%S')}")
        else:
            render_status_panel(
                api_status="unknown",
                mcp_status="unknown",
                llm_status="unknown"
            )

        st.markdown("---")

        # Settings
        st.markdown("### Settings")

        # API URL configuration
        new_url = st.text_input(
            "API Server URL",
            value=st.session_state.api_base_url,
            help="URL of the FastAPI backend server"
        )
        if new_url != st.session_state.api_base_url:
            st.session_state.api_base_url = new_url
            st.session_state.health_status = None  # Reset health status

        # Theme selection
        themes = ["general", "hr_policies", "technical_docs", "product_info", "training"]
        st.session_state.selected_theme = st.selectbox(
            "Knowledge Theme",
            options=themes,
            index=themes.index(st.session_state.selected_theme),
            help="Filter queries to a specific knowledge domain"
        )

        st.markdown("---")

        # Session Info
        st.markdown("### Session Info")
        st.caption(f"Session: {st.session_state.session_id}")
        st.caption(f"User: {st.session_state.user_id}")

        st.markdown("---")

        # Conversation History (Placeholder)
        st.markdown("### Conversation History")
        render_info_box(
            "Coming Soon",
            "Previous conversations will be available in a future update."
        )

        # Placeholder for history list
        if st.session_state.conversation_history:
            for conv in st.session_state.conversation_history[:5]:
                st.button(
                    conv.get("title", "Untitled"),
                    key=f"conv_{conv.get('id')}",
                    use_container_width=True,
                    disabled=True
                )
        else:
            st.caption("No previous conversations")


# =============================================================================
# Document Upload Tab
# =============================================================================

def render_document_upload():
    """Render the document upload section."""
    st.markdown("### Upload Documents")
    st.markdown("Upload PDF documents to add them to the knowledge base.")

    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Select a PDF document to upload"
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        upload_theme = st.selectbox(
            "Document Theme",
            options=["general", "hr_policies", "technical_docs", "product_info", "training"],
            index=0,
            key="upload_theme"
        )

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)  # Spacing
        upload_button = st.button(
            "Upload Document",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True
        )

    # Handle upload
    if upload_button and uploaded_file is not None:
        with st.spinner("Uploading and processing document..."):
            client = get_api_client()
            result = client.upload_document_bytes(
                file_bytes=uploaded_file.getvalue(),
                filename=uploaded_file.name,
                content_type="application/pdf",
                theme=upload_theme,
                session_id=st.session_state.session_id,
                user_id=st.session_state.user_id
            )

            if result.get("status") == "success":
                render_success_message(
                    f"Document '{uploaded_file.name}' uploaded successfully! "
                    f"Created {result.get('chunks_created', 0)} chunks."
                )
                # Clear the uploader
                st.rerun()
            else:
                render_error_message(result.get("error", "Upload failed"))


# =============================================================================
# Document List Tab
# =============================================================================

def render_document_list():
    """Render the document list section."""
    st.markdown("### Document Library")
    st.markdown("View and manage documents in the knowledge base.")

    # Refresh button
    if st.button("Refresh List", key="refresh_docs"):
        st.rerun()

    # Get document list
    client = get_api_client()
    result = client.list_documents(
        limit=100,
        session_id=st.session_state.session_id,
        user_id=st.session_state.user_id
    )

    if result.get("status") == "error":
        render_error_message(result.get("error", "Failed to load documents"))
        return

    documents = result.get("documents", [])

    if not documents:
        render_empty_state(
            title="No Documents Yet",
            message="Upload documents using the 'Upload' tab to get started.",
            icon="document"
        )
        return

    # Display stats
    stats = result.get("stats", {})
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Documents", len(documents))
    with col2:
        st.metric("Total Chunks", stats.get("total_chunks", "-"))
    with col3:
        st.metric("Themes", len(set(d.get("theme", "general") for d in documents)))

    st.markdown("---")

    # Document list
    for doc in documents:
        doc_id = doc.get("document_id", doc.get("id", "unknown"))
        filename = doc.get("filename", doc.get("name", "Unknown"))
        theme = doc.get("theme", "general")
        page_count = doc.get("page_count")
        chunk_count = doc.get("chunk_count")
        upload_date = doc.get("upload_date", doc.get("created_at"))

        col1, col2 = st.columns([5, 1])

        with col1:
            st.markdown(f"""
            <div style="
                background-color: #1e1e1e;
                border-radius: 8px;
                padding: 12px 16px;
                margin: 4px 0;
            ">
                <div style="font-weight: 500; color: white; margin-bottom: 4px;">
                    {filename}
                </div>
                <div style="display: flex; gap: 16px; flex-wrap: wrap;">
                    <span style="font-size: 0.8rem; color: #888;">
                        Theme: <span style="color: #4a90d9;">{theme}</span>
                    </span>
                    {f'<span style="font-size: 0.8rem; color: #888;">Pages: {page_count}</span>' if page_count else ''}
                    {f'<span style="font-size: 0.8rem; color: #888;">Chunks: {chunk_count}</span>' if chunk_count else ''}
                </div>
                {f'<div style="font-size: 0.7rem; color: #666; margin-top: 4px;">ID: {doc_id[:16]}...</div>' if len(str(doc_id)) > 16 else f'<div style="font-size: 0.7rem; color: #666; margin-top: 4px;">ID: {doc_id}</div>'}
            </div>
            """, unsafe_allow_html=True)

        with col2:
            if st.button("Delete", key=f"del_{doc_id}", type="secondary"):
                with st.spinner("Deleting..."):
                    delete_result = client.delete_document(
                        document_id=doc_id,
                        session_id=st.session_state.session_id,
                        user_id=st.session_state.user_id
                    )
                    if delete_result.get("status") == "success":
                        st.success("Deleted!")
                        st.rerun()
                    else:
                        st.error(delete_result.get("error", "Delete failed"))


# =============================================================================
# Query/Chat Tab
# =============================================================================

def render_chat_interface():
    """Render the chat/query interface."""
    st.markdown("### Ask Questions")
    st.markdown("Ask questions about your uploaded documents.")

    # Chat history display
    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages:
            render_empty_state(
                title="Start a Conversation",
                message="Ask a question about your documents to get started.",
                icon="chat"
            )
        else:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

                    # Show citations for assistant messages
                    if msg["role"] == "assistant" and msg.get("citations"):
                        with st.expander("View Sources", expanded=False):
                            for i, citation in enumerate(msg["citations"], 1):
                                source = citation.get("source", citation.get("document_name", "Unknown"))
                                page = citation.get("page", citation.get("page_number"))
                                score = citation.get("similarity_score", citation.get("score"))

                                citation_text = f"**{i}. {source}**"
                                if page:
                                    citation_text += f" (page {page})"
                                if score:
                                    citation_text += f" - {score:.0%} relevance"

                                st.markdown(citation_text)
                                if citation.get("text_preview"):
                                    st.caption(f"_{citation['text_preview'][:200]}..._")

    # Query input
    st.markdown("---")

    # Input area
    query = st.chat_input(
        "Ask a question about your documents...",
        key="query_input"
    )

    # Process query
    if query:
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": query,
            "timestamp": datetime.now()
        })

        # Send query to API
        with st.spinner("Searching documents and generating answer..."):
            client = get_api_client()
            result = client.send_query(
                query=query,
                theme=st.session_state.selected_theme,
                max_chunks=5,
                include_citations=True,
                session_id=st.session_state.session_id,
                user_id=st.session_state.user_id
            )

        # Process response
        if result.get("status") == "success":
            answer = result.get("answer", "No answer generated.")
            citations = result.get("citations", [])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "timestamp": datetime.now()
            })
        else:
            error_msg = result.get("error", "Failed to process query")
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"I encountered an error: {error_msg}",
                "citations": [],
                "timestamp": datetime.now()
            })

        # Rerun to display new messages
        st.rerun()

    # Clear chat button
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("Clear Chat", type="secondary"):
            st.session_state.messages = []
            st.rerun()


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application entry point."""
    # Render sidebar
    render_sidebar()

    # Main content area
    st.title("Knowledge Bot")
    st.markdown("*RAG-powered team knowledge management*")

    # Create tabs
    tab_chat, tab_upload, tab_documents = st.tabs([
        "Chat",
        "Upload Documents",
        "Document Library"
    ])

    with tab_chat:
        render_chat_interface()

    with tab_upload:
        render_document_upload()

    with tab_documents:
        render_document_list()


if __name__ == "__main__":
    main()
