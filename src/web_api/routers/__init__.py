"""
Web API Routers Package

This package contains FastAPI routers for the Knowledge Lookup Bot API.
Each router handles specific functionality and forwards requests to MCP Server.

Routers:
- health: Health check and status endpoints
- query: RAG query endpoints
- documents: Document upload and index management
"""

from . import health
from . import query
from . import documents

__all__ = ["health", "query", "documents"]
