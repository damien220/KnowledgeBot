"""
Knowledge Bot UI Package.

Streamlit-based web interface for the Knowledge Bot RAG application.
"""

from ui.api_client import (
    APIClient,
    get_client,
    ConnectionStatus,
    ServiceStatus,
    HealthStatus
)
from ui.components import (
    render_status_panel,
    render_traffic_light,
    render_chat_message,
    render_citations,
    render_document_card,
    render_empty_state,
    render_error_message,
    render_success_message,
    render_info_box,
    StatusColor,
    get_status_color
)

__all__ = [
    # API Client
    "APIClient",
    "get_client",
    "ConnectionStatus",
    "ServiceStatus",
    "HealthStatus",
    # Components
    "render_status_panel",
    "render_traffic_light",
    "render_chat_message",
    "render_citations",
    "render_document_card",
    "render_empty_state",
    "render_error_message",
    "render_success_message",
    "render_info_box",
    "StatusColor",
    "get_status_color",
]
