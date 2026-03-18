"""
Reusable UI Components for Knowledge Bot.

Contains traffic light status indicators, styled containers,
and other reusable Streamlit components.
"""

import streamlit as st
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from enum import Enum
from datetime import datetime


class StatusColor(Enum):
    """Traffic light colors for status indicators."""
    GREEN = "#28a745"   # Connected/Healthy
    YELLOW = "#ffc107"  # Degraded/Warning
    RED = "#dc3545"     # Disconnected/Error
    GRAY = "#6c757d"    # Unknown


def get_status_color(status: str) -> StatusColor:
    """Map status string to color."""
    status_lower = status.lower()
    if status_lower in ["connected", "healthy", "success", "ready"]:
        return StatusColor.GREEN
    elif status_lower in ["degraded", "warning", "partial"]:
        return StatusColor.YELLOW
    elif status_lower in ["disconnected", "error", "unhealthy", "failed"]:
        return StatusColor.RED
    else:
        return StatusColor.GRAY


def render_traffic_light(
    label: str,
    status: str,
    message: Optional[str] = None,
    size: str = "medium"
) -> None:
    """
    Render a traffic light status indicator.

    Args:
        label: Label for the indicator (e.g., "MCP Server")
        status: Status string (connected, disconnected, etc.)
        message: Optional tooltip/status message
        size: Size of the indicator (small, medium, large)
    """
    color = get_status_color(status)

    # Size configurations
    sizes = {
        "small": {"dot": 12, "font": "0.8rem"},
        "medium": {"dot": 16, "font": "0.9rem"},
        "large": {"dot": 20, "font": "1rem"}
    }
    config = sizes.get(size, sizes["medium"])

    # Create the indicator HTML
    indicator_html = f"""
    <div style="display: flex; align-items: center; gap: 8px; margin: 4px 0;">
        <div style="
            width: {config['dot']}px;
            height: {config['dot']}px;
            border-radius: 50%;
            background-color: {color.value};
            box-shadow: 0 0 8px {color.value}80;
            flex-shrink: 0;
        "></div>
        <div style="display: flex; flex-direction: column;">
            <span style="font-size: {config['font']}; font-weight: 500;">{label}</span>
            {f'<span style="font-size: 0.75rem; color: #888;">{message}</span>' if message else ''}
        </div>
    </div>
    """

    st.markdown(indicator_html, unsafe_allow_html=True)


def render_status_panel(
    api_status: str,
    mcp_status: str,
    llm_status: str,
    api_message: Optional[str] = None,
    mcp_message: Optional[str] = None,
    llm_message: Optional[str] = None
) -> None:
    """
    Render a panel with all service status indicators.

    Args:
        api_status: API server status
        mcp_status: MCP Server status
        llm_status: LLM status
        api_message: Optional API status message
        mcp_message: Optional MCP status message
        llm_message: Optional LLM status message
    """
    st.markdown("""
    <div style="
        background-color: #1e1e1e;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 16px;
    ">
        <div style="font-size: 0.85rem; color: #888; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.5px;">
            System Status
        </div>
    """, unsafe_allow_html=True)

    render_traffic_light("API Server", api_status, api_message, "small")
    render_traffic_light("MCP Server", mcp_status, mcp_message, "small")
    render_traffic_light("LLM Model", llm_status, llm_message, "small")

    st.markdown("</div>", unsafe_allow_html=True)


def render_chat_message(
    role: str,
    content: str,
    timestamp: Optional[datetime] = None,
    citations: Optional[List[Dict[str, Any]]] = None
) -> None:
    """
    Render a chat message bubble.

    Args:
        role: Message role (user or assistant)
        content: Message content
        timestamp: Optional message timestamp
        citations: Optional list of citations for assistant messages
    """
    is_user = role.lower() == "user"

    # Style based on role
    if is_user:
        bg_color = "#0066cc"
        align = "flex-end"
        border_radius = "18px 18px 4px 18px"
    else:
        bg_color = "#2d2d2d"
        align = "flex-start"
        border_radius = "18px 18px 18px 4px"

    # Format timestamp
    time_str = ""
    if timestamp:
        time_str = timestamp.strftime("%H:%M")

    message_html = f"""
    <div style="display: flex; justify-content: {align}; margin: 8px 0;">
        <div style="
            max-width: 80%;
            background-color: {bg_color};
            padding: 12px 16px;
            border-radius: {border_radius};
            color: white;
        ">
            <div style="white-space: pre-wrap;">{content}</div>
            {f'<div style="font-size: 0.7rem; color: #aaa; margin-top: 4px; text-align: right;">{time_str}</div>' if time_str else ''}
        </div>
    </div>
    """

    st.markdown(message_html, unsafe_allow_html=True)

    # Render citations if present
    if citations and not is_user:
        render_citations(citations)


def render_citations(citations: List[Dict[str, Any]]) -> None:
    """
    Render citation references.

    Args:
        citations: List of citation dictionaries with source info
    """
    if not citations:
        return

    st.markdown("""
    <div style="
        margin: 4px 0 8px 0;
        padding: 8px 12px;
        background-color: #1a1a2e;
        border-radius: 8px;
        border-left: 3px solid #4a90d9;
    ">
        <div style="font-size: 0.75rem; color: #888; margin-bottom: 4px;">Sources:</div>
    """, unsafe_allow_html=True)

    for i, citation in enumerate(citations, 1):
        source = citation.get("source", citation.get("document_name", "Unknown"))
        page = citation.get("page", citation.get("page_number"))
        score = citation.get("similarity_score", citation.get("score"))

        citation_text = f"{i}. {source}"
        if page:
            citation_text += f" (p. {page})"
        if score:
            citation_text += f" - {score:.0%} match"

        st.markdown(f"""
        <div style="font-size: 0.8rem; color: #b0b0b0; margin: 2px 0;">
            {citation_text}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_document_card(
    document_id: str,
    filename: str,
    theme: str = "general",
    page_count: Optional[int] = None,
    chunk_count: Optional[int] = None,
    upload_date: Optional[str] = None,
    on_delete: bool = False
) -> Optional[bool]:
    """
    Render a document card in the document list.

    Args:
        document_id: Document identifier
        filename: Document filename
        theme: Knowledge domain
        page_count: Number of pages
        chunk_count: Number of chunks
        upload_date: Upload timestamp
        on_delete: Whether to show delete button

    Returns:
        True if delete button was clicked, None otherwise
    """
    delete_clicked = False

    with st.container():
        col1, col2 = st.columns([4, 1])

        with col1:
            st.markdown(f"""
            <div style="
                background-color: #2d2d2d;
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
                {f'<div style="font-size: 0.7rem; color: #666; margin-top: 4px;">Uploaded: {upload_date}</div>' if upload_date else ''}
            </div>
            """, unsafe_allow_html=True)

        with col2:
            if on_delete:
                if st.button("Delete", key=f"delete_{document_id}", type="secondary"):
                    delete_clicked = True

    return delete_clicked if on_delete else None


def render_empty_state(
    title: str,
    message: str,
    icon: str = "info"
) -> None:
    """
    Render an empty state placeholder.

    Args:
        title: Empty state title
        message: Descriptive message
        icon: Icon name (info, document, chat, search)
    """
    icons = {
        "info": "info-circle",
        "document": "file-earmark-text",
        "chat": "chat-dots",
        "search": "search"
    }

    st.markdown(f"""
    <div style="
        text-align: center;
        padding: 40px 20px;
        color: #888;
    ">
        <div style="font-size: 3rem; margin-bottom: 16px; opacity: 0.5;">
            {"No documents" if icon == "document" else "No messages" if icon == "chat" else "i"}
        </div>
        <div style="font-size: 1.1rem; font-weight: 500; margin-bottom: 8px;">
            {title}
        </div>
        <div style="font-size: 0.9rem;">
            {message}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_loading_spinner(message: str = "Processing...") -> None:
    """
    Render a loading spinner with message.

    Args:
        message: Loading message to display
    """
    st.markdown(f"""
    <div style="
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        padding: 20px;
        color: #888;
    ">
        <div class="loader"></div>
        <span>{message}</span>
    </div>
    <style>
        .loader {{
            width: 20px;
            height: 20px;
            border: 2px solid #333;
            border-top-color: #4a90d9;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }}
        @keyframes spin {{
            to {{ transform: rotate(360deg); }}
        }}
    </style>
    """, unsafe_allow_html=True)


def render_error_message(message: str) -> None:
    """
    Render an error message.

    Args:
        message: Error message to display
    """
    st.markdown(f"""
    <div style="
        background-color: #3d1f1f;
        border-left: 4px solid #dc3545;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 8px 0;
    ">
        <div style="color: #ff6b6b; font-weight: 500;">Error</div>
        <div style="color: #ffaaaa; font-size: 0.9rem;">{message}</div>
    </div>
    """, unsafe_allow_html=True)


def render_success_message(message: str) -> None:
    """
    Render a success message.

    Args:
        message: Success message to display
    """
    st.markdown(f"""
    <div style="
        background-color: #1f3d1f;
        border-left: 4px solid #28a745;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 8px 0;
    ">
        <div style="color: #6bff6b; font-weight: 500;">Success</div>
        <div style="color: #aaffaa; font-size: 0.9rem;">{message}</div>
    </div>
    """, unsafe_allow_html=True)


def render_info_box(title: str, content: str) -> None:
    """
    Render an information box.

    Args:
        title: Box title
        content: Box content
    """
    st.markdown(f"""
    <div style="
        background-color: #1f2d3d;
        border-left: 4px solid #4a90d9;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 8px 0;
    ">
        <div style="color: #6b9fff; font-weight: 500;">{title}</div>
        <div style="color: #aaccff; font-size: 0.9rem;">{content}</div>
    </div>
    """, unsafe_allow_html=True)
