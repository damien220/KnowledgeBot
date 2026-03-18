"""
Web API - Response Models

This module defines Pydantic models for all API response payloads.
These models provide validation, serialization, and documentation for the API.

Core Dependencies:
- Uses Pydantic v2 for data validation (aligned with MCP Server)
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class ResponseStatus(str, Enum):
    """Enum for response status."""
    SUCCESS = "success"
    ERROR = "error"
    WARNING = "warning"


class Citation(BaseModel):
    """
    Model for document citation/source reference.

    Used in QueryResponse to cite sources for answers.
    """
    document_id: Optional[str] = Field(
        None,
        description="Unique document identifier"
    )

    filename: Optional[str] = Field(
        None,
        description="Original filename"
    )

    page_number: Optional[int] = Field(
        None,
        description="Page number in the source document"
    )

    chunk_id: Optional[str] = Field(
        None,
        description="Unique chunk identifier"
    )

    similarity_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Similarity score (0-1) between query and chunk"
    )

    text_preview: Optional[str] = Field(
        None,
        description="Preview of the source text"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "handbook_abc123",
                "filename": "employee_handbook.pdf",
                "page_number": 5,
                "chunk_id": "handbook_abc123_chunk_0_def456",
                "similarity_score": 0.89,
                "text_preview": "The company provides 15 days of paid vacation..."
            }
        }


class QueryResponse(BaseModel):
    """
    Response model for RAG query endpoint.

    Returned by: POST /api/v1/query

    Example:
        {
            "answer": "The company provides 15 days of paid vacation per year...",
            "citations": [...],
            "chunks_used": 3,
            "status": "success",
            "error": null,
            "processing_time": 2.34,
            "timestamp": "2026-01-09T12:34:56Z"
        }
    """
    answer: str = Field(
        ...,
        description="Generated answer to the user's query"
    )

    citations: List[Citation] = Field(
        default_factory=list,
        description="List of source citations for the answer"
    )

    chunks_used: int = Field(
        default=0,
        ge=0,
        description="Number of document chunks used for answer generation"
    )

    status: ResponseStatus = Field(
        default=ResponseStatus.SUCCESS,
        description="Response status: success, error, or warning"
    )

    error: Optional[str] = Field(
        None,
        description="Error message if query failed"
    )

    processing_time: Optional[float] = Field(
        None,
        ge=0.0,
        description="Processing time in seconds"
    )

    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response timestamp (UTC)"
    )

    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional metadata (session_id, model used, etc.)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "The company provides 15 days of paid vacation per year for full-time employees.",
                "citations": [
                    {
                        "document_id": "handbook_abc123",
                        "filename": "employee_handbook.pdf",
                        "page_number": 5,
                        "similarity_score": 0.89,
                        "text_preview": "Full-time employees receive 15 days of paid vacation annually..."
                    }
                ],
                "chunks_used": 3,
                "status": "success",
                "error": None,
                "processing_time": 2.34,
                "timestamp": "2026-01-09T12:34:56Z"
            }
        }


class DocumentUploadResponse(BaseModel):
    """
    Response model for document upload endpoint.

    Returned by: POST /api/v1/documents/upload

    Example:
        {
            "document_id": "handbook_abc123",
            "status": "success",
            "chunks_created": 42,
            "processing_time": 5.67,
            "file_size_bytes": 1024000,
            "page_count": 15,
            "error": null,
            "timestamp": "2026-01-09T12:34:56Z"
        }
    """
    document_id: Optional[str] = Field(
        None,
        description="Unique identifier assigned to the uploaded document"
    )

    status: ResponseStatus = Field(
        ...,
        description="Upload status: success, error, or warning"
    )

    chunks_created: int = Field(
        default=0,
        ge=0,
        description="Number of text chunks created from the document"
    )

    processing_time: float = Field(
        default=0.0,
        ge=0.0,
        description="Processing time in seconds"
    )

    file_size_bytes: Optional[int] = Field(
        None,
        ge=0,
        description="Size of the uploaded file in bytes"
    )

    page_count: Optional[int] = Field(
        None,
        ge=0,
        description="Number of pages in the document (for PDFs)"
    )

    error: Optional[str] = Field(
        None,
        description="Error message if upload failed"
    )

    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response timestamp (UTC)"
    )

    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional metadata (theme, filename, etc.)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "handbook_abc123",
                "status": "success",
                "chunks_created": 42,
                "processing_time": 5.67,
                "file_size_bytes": 1024000,
                "page_count": 15,
                "error": None,
                "timestamp": "2026-01-09T12:34:56Z",
                "metadata": {
                    "theme": "hr_policies",
                    "filename": "employee_handbook.pdf"
                }
            }
        }


class DocumentInfo(BaseModel):
    """
    Model for document information in index listings.
    """
    document_id: str = Field(
        ...,
        description="Unique document identifier"
    )

    filename: Optional[str] = Field(
        None,
        description="Original filename"
    )

    upload_date: Optional[str] = Field(
        None,
        description="Upload timestamp"
    )

    theme: str = Field(
        default="general",
        description="Knowledge domain/theme"
    )

    page_count: Optional[int] = Field(
        None,
        description="Number of pages"
    )

    chunk_count: Optional[int] = Field(
        None,
        description="Number of chunks created"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "document_id": "handbook_abc123",
                "filename": "employee_handbook.pdf",
                "upload_date": "2026-01-09T12:34:56Z",
                "theme": "hr_policies",
                "page_count": 15,
                "chunk_count": 42
            }
        }


class CollectionStats(BaseModel):
    """
    Model for vector database collection statistics.
    """
    collection_name: str = Field(
        ...,
        description="Name of the ChromaDB collection"
    )

    total_chunks: int = Field(
        ...,
        ge=0,
        description="Total number of chunks in the collection"
    )

    unique_documents: int = Field(
        ...,
        ge=0,
        description="Number of unique documents"
    )

    distance_metric: str = Field(
        ...,
        description="Distance metric used (cosine, l2, ip)"
    )

    persist_directory: Optional[str] = Field(
        None,
        description="Path to persistent storage"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "collection_name": "knowledge_base",
                "total_chunks": 1250,
                "unique_documents": 30,
                "distance_metric": "cosine",
                "persist_directory": "./data/vector_db"
            }
        }


class IndexResponse(BaseModel):
    """
    Response model for index management endpoint.

    Returned by: POST /api/v1/index

    The structure varies based on the action performed.

    Examples:
        List action:
        {
            "status": "success",
            "action": "list",
            "documents": [...],
            "count": 30,
            "limit": 100,
            "offset": 0
        }

        Stats action:
        {
            "status": "success",
            "action": "stats",
            "stats": {...}
        }

        Delete action:
        {
            "status": "success",
            "action": "delete",
            "document_id": "handbook_abc123",
            "chunks_deleted": 42
        }
    """
    status: ResponseStatus = Field(
        ...,
        description="Response status: success, error, or warning"
    )

    action: str = Field(
        ...,
        description="Action that was performed (list, stats, search, delete)"
    )

    documents: Optional[List[DocumentInfo]] = Field(
        None,
        description="List of documents (for list/search actions)"
    )

    count: Optional[int] = Field(
        None,
        ge=0,
        description="Number of documents returned (for list/search)"
    )

    limit: Optional[int] = Field(
        None,
        description="Limit used for pagination (for list action)"
    )

    offset: Optional[int] = Field(
        None,
        description="Offset used for pagination (for list action)"
    )

    stats: Optional[CollectionStats] = Field(
        None,
        description="Collection statistics (for stats action)"
    )

    document_id: Optional[str] = Field(
        None,
        description="Document ID (for delete action)"
    )

    chunks_deleted: Optional[int] = Field(
        None,
        ge=0,
        description="Number of chunks deleted (for delete action)"
    )

    filters: Optional[Dict[str, Any]] = Field(
        None,
        description="Filters used (for search action)"
    )

    error: Optional[str] = Field(
        None,
        description="Error message if operation failed"
    )

    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response timestamp (UTC)"
    )

    class Config:
        json_schema_extra = {
            "examples": [
                {
                    "status": "success",
                    "action": "list",
                    "documents": [
                        {
                            "document_id": "handbook_abc123",
                            "filename": "employee_handbook.pdf",
                            "theme": "hr_policies",
                            "page_count": 15
                        }
                    ],
                    "count": 1,
                    "limit": 100,
                    "offset": 0
                },
                {
                    "status": "success",
                    "action": "stats",
                    "stats": {
                        "total_chunks": 1250,
                        "unique_documents": 30,
                        "distance_metric": "cosine"
                    }
                },
                {
                    "status": "success",
                    "action": "delete",
                    "document_id": "handbook_abc123",
                    "chunks_deleted": 42
                }
            ]
        }


class HealthCheckResponse(BaseModel):
    """
    Response model for health check endpoint.

    Returned by: GET /api/v1/health

    Example:
        {
            "status": "healthy",
            "version": "1.0.0",
            "timestamp": "2026-01-09T12:34:56Z",
            "services": {
                "vector_db": "connected",
                "mcp_server": "running",
                "llm": "available"
            }
        }
    """
    status: str = Field(
        ...,
        description="Overall health status: healthy, degraded, unhealthy"
    )

    version: str = Field(
        ...,
        description="API version"
    )

    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Health check timestamp (UTC)"
    )

    services: Optional[Dict[str, str]] = Field(
        None,
        description="Status of individual services (if details requested)"
    )

    uptime_seconds: Optional[float] = Field(
        None,
        ge=0.0,
        description="Server uptime in seconds"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "timestamp": "2026-01-09T12:34:56Z",
                "services": {
                    "vector_db": "connected",
                    "mcp_server": "running",
                    "llm": "available"
                },
                "uptime_seconds": 3600.5
            }
        }


class ErrorResponse(BaseModel):
    """
    Generic error response model for all API endpoints.

    Used for standardized error reporting across the API.

    Example:
        {
            "status": "error",
            "error_code": "VALIDATION_ERROR",
            "message": "Invalid query parameter",
            "details": "Query cannot be empty",
            "timestamp": "2026-01-09T12:34:56Z"
        }
    """
    status: ResponseStatus = Field(
        default=ResponseStatus.ERROR,
        description="Response status (always 'error')"
    )

    error_code: str = Field(
        ...,
        description="Machine-readable error code"
    )

    message: str = Field(
        ...,
        description="Human-readable error message"
    )

    details: Optional[str] = Field(
        None,
        description="Additional error details"
    )

    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Error timestamp (UTC)"
    )

    request_id: Optional[str] = Field(
        None,
        description="Request ID for tracking"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "error",
                "error_code": "VALIDATION_ERROR",
                "message": "Invalid query parameter",
                "details": "Query cannot be empty or only whitespace",
                "timestamp": "2026-01-09T12:34:56Z",
                "request_id": "req_abc123"
            }
        }
