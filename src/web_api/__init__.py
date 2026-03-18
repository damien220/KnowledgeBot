"""
Web API Package

FastAPI-based web gateway for the Knowledge Lookup Bot.
All data processing is delegated to MCP Server via mcp_adapter.

Components:
- main: FastAPI application entry point
- config: Configuration management
- mcp_adapter: MCP Server communication bridge
- models: Pydantic request/response models
- routers: API endpoint handlers
"""

from .config import get_settings, WebAPISettings
from .mcp_adapter import get_mcp_adapter, MCPAdapter, MCPAdapterError

__all__ = [
    "get_settings",
    "WebAPISettings",
    "get_mcp_adapter",
    "MCPAdapter",
    "MCPAdapterError",
]
