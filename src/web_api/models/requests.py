"""
Web API - Request Models

This module defines Pydantic models for all API request payloads.
These models provide validation, serialization, and documentation for the API.

Core Dependencies:
- Uses Pydantic v2 for data validation (aligned with MCP Server)
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field, validator
from enum import Enum


class IndexAction(str, Enum):
    """Enum for index management actions."""
    LIST = "list"
    STATS = "stats"
    SEARCH = "search"
    DELETE = "delete"


class QueryRequest(BaseModel):
    """
    Request model for RAG query endpoint.

    Used by: POST /api/v1/query

    Example:
        {
            "query": "What is the team vacation policy?",
            "theme": "hr_policies",
            "max_chunks": 5,
            "include_citations": true,
            "session_id": "session_123",
            "user_id": "user_001"
        }
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="User's question or query",
        example="What is the team vacation policy?"
    )

    theme: Optional[str] = Field(
        None,
        max_length=100,
        description="Knowledge domain/theme to filter results",
        example="hr_policies"
    )

    max_chunks: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of chunks to retrieve",
        example=5
    )

    include_citations: bool = Field(
        default=True,
        description="Whether to include source citations in response"
    )

    session_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        description="Session identifier for tracking",
        example="session_123"
    )

    user_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=64,
        description="User identifier",
        example="user_001"
    )

    @validator('query')
    def validate_query(cls, v):
        """Validate query is not just whitespace."""
        if not v.strip():
            raise ValueError("Query cannot be empty or only whitespace")
        return v.strip()

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is the team vacation policy?",
                "theme": "hr_policies",
                "max_chunks": 5,
                "include_citations": True,
                "session_id": "session_123",
                "user_id": "user_001"
            }
        }


class DocumentUploadRequest(BaseModel):
    """
    Request model for document upload endpoint.

    Note: This model is for JSON metadata. The actual file is uploaded
    as multipart/form-data separately.

    Used by: POST /api/v1/documents/upload

    Example:
        {
            "filename": "employee_handbook.pdf",
            "theme": "hr_policies",
            "metadata": {
                "department": "HR",
                "year": 2024
            },
            "session_id": "session_123",
            "user_id": "user_001"
        }
    """
    filename: Optional[str] = Field(
        None,
        max_length=255,
        description="Original filename (auto-detected if not provided)",
        example="employee_handbook.pdf"
    )

    theme: str = Field(
        default="general",
        max_length=100,
        description="Knowledge domain/theme for this document",
        example="hr_policies"
    )

    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional custom metadata for the document",
        example={"department": "HR", "year": 2024}
    )

    session_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        description="Session identifier",
        example="session_123"
    )

    user_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=64,
        description="User identifier",
        example="user_001"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "filename": "employee_handbook.pdf",
                "theme": "hr_policies",
                "metadata": {
                    "department": "HR",
                    "year": 2024
                },
                "session_id": "session_123",
                "user_id": "user_001"
            }
        }


class IndexRequest(BaseModel):
    """
    Request model for index management endpoint.

    Used by: POST /api/v1/index

    Examples:
        List documents:
        {
            "action": "list",
            "limit": 100,
            "offset": 0
        }

        Get stats:
        {
            "action": "stats"
        }

        Search documents:
        {
            "action": "search",
            "filters": {"theme": "hr_policies"}
        }

        Delete document:
        {
            "action": "delete",
            "document_id": "handbook_abc123"
        }
    """
    action: IndexAction = Field(
        ...,
        description="Action to perform: list, stats, search, delete"
    )

    document_id: Optional[str] = Field(
        None,
        max_length=255,
        description="Document ID (required for 'delete' action)",
        example="handbook_abc123"
    )

    filters: Optional[Dict[str, Any]] = Field(
        None,
        description="Metadata filters for 'search' action",
        example={"theme": "hr_policies", "year": 2024}
    )

    limit: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of results for 'list' action"
    )

    offset: int = Field(
        default=0,
        ge=0,
        description="Offset for pagination in 'list' action"
    )

    session_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=128,
        description="Session identifier",
        example="session_123"
    )

    user_id: Optional[str] = Field(
        None,
        min_length=1,
        max_length=64,
        description="User identifier",
        example="user_001"
    )

    @validator('document_id')
    def validate_document_id_for_delete(cls, v, values):
        """Validate document_id is provided for delete action."""
        if 'action' in values and values['action'] == IndexAction.DELETE:
            if not v:
                raise ValueError("document_id is required for delete action")
        return v

    @validator('filters')
    def validate_filters_for_search(cls, v, values):
        """Validate filters are provided for search action."""
        if 'action' in values and values['action'] == IndexAction.SEARCH:
            if not v:
                raise ValueError("filters are required for search action")
        return v

    class Config:
        json_schema_extra = {
            "examples": [
                {
                    "action": "list",
                    "limit": 100,
                    "offset": 0,
                    "session_id": "session_123"
                },
                {
                    "action": "stats",
                    "session_id": "session_123"
                },
                {
                    "action": "search",
                    "filters": {"theme": "hr_policies"},
                    "session_id": "session_123"
                },
                {
                    "action": "delete",
                    "document_id": "handbook_abc123",
                    "session_id": "session_123"
                }
            ]
        }


class HealthCheckRequest(BaseModel):
    """
    Request model for health check endpoint (typically no body needed).

    Used by: GET /api/v1/health
    """
    include_details: bool = Field(
        default=False,
        description="Whether to include detailed health information"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "include_details": False
            }
        }
