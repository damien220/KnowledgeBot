"""
Web API Models Package

This package contains Pydantic models for API requests and responses.

Usage:
    from web_api.models import QueryRequest, QueryResponse
    from web_api.models import DocumentUploadRequest, DocumentUploadResponse
    from web_api.models import IndexRequest, IndexResponse
    from web_api.models import HealthCheckResponse, ErrorResponse
"""

# Request Models
from .requests import (
    QueryRequest,
    DocumentUploadRequest,
    IndexRequest,
    HealthCheckRequest,
    IndexAction,
)

# Response Models
from .responses import (
    QueryResponse,
    DocumentUploadResponse,
    IndexResponse,
    HealthCheckResponse,
    ErrorResponse,
    Citation,
    DocumentInfo,
    CollectionStats,
    ResponseStatus,
)

__all__ = [
    # Request Models
    "QueryRequest",
    "DocumentUploadRequest",
    "IndexRequest",
    "HealthCheckRequest",
    "IndexAction",

    # Response Models
    "QueryResponse",
    "DocumentUploadResponse",
    "IndexResponse",
    "HealthCheckResponse",
    "ErrorResponse",
    "Citation",
    "DocumentInfo",
    "CollectionStats",
    "ResponseStatus",
]
