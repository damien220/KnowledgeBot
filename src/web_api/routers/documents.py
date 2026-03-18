"""
Web API - Documents Router

Provides document upload and index management endpoints.
This router handles file upload and forwards processing to MCP Server.

Architecture:
- Client uploads file via POST /api/v1/documents/upload
- Router saves file to disk (temporary storage)
- Router forwards file path to MCP Server via mcp_adapter
- MCP Server processes document (extraction, chunking, embedding, indexing)
- Router returns response to client

The router ONLY handles HTTP/file concerns - all document processing is in MCP Server.
"""

import os
import sys
import uuid
import aiofiles
from datetime import datetime
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from typing import Optional

from ..config import get_settings, WebAPISettings
from ..mcp_adapter import get_mcp_adapter, MCPAdapter, MCPAdapterError
from ..models import (
    DocumentUploadResponse,
    IndexRequest,
    IndexResponse,
    DocumentInfo,
    CollectionStats,
    ResponseStatus
)

router = APIRouter()


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(..., description="Document file to upload"),
    theme: str = Form(default="general", description="Knowledge domain"),
    session_id: Optional[str] = Form(default=None),
    user_id: Optional[str] = Form(default=None),
    settings: WebAPISettings = Depends(get_settings),
    adapter: MCPAdapter = Depends(get_mcp_adapter)
) -> DocumentUploadResponse:
    """
    Upload a document to the knowledge base.

    This endpoint:
    1. Validates file type and size
    2. Saves file to disk
    3. Forwards to MCP Server for processing

    All document processing (text extraction, chunking, embedding) happens in MCP Server.

    Args:
        file: Document file (PDF supported, more formats coming)
        theme: Knowledge domain for categorization
        session_id: Session tracking
        user_id: User identifier

    Returns:
        DocumentUploadResponse with processing results
    """
    start_time = time.time()

    # Validate file extension
    filename = file.filename or "document"
    ext = Path(filename).suffix.lower().lstrip(".")

    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Allowed: {settings.allowed_extensions}"
        )

    # Read file content to check size
    content = await file.read()
    if len(content) > settings.max_upload_size:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {settings.max_upload_size // 1024 // 1024}MB"
        )

    # Save file to storage
    os.makedirs(settings.document_storage_path, exist_ok=True)
    file_id = f"{uuid.uuid4().hex[:8]}_{filename}"
    file_path = os.path.join(settings.document_storage_path, file_id)

    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)

    try:
        # Forward to MCP Server - NO local processing
        mcp_response = await adapter.upload_document(
            file_path=file_path,
            filename=filename,
            session_id=session_id,
            user_id=user_id,
            theme=theme
        )

        processing_time = time.time() - start_time

        # Extract tool results
        tool_results = mcp_response.get("tool_results", [])
        if not tool_results:
            return DocumentUploadResponse(
                document_id=None,
                status=ResponseStatus.ERROR,
                error="No response from MCP Server",
                processing_time=processing_time
            )

        result = tool_results[0].get("result", {})

        # Check for errors
        if result.get("error"):
            return DocumentUploadResponse(
                document_id=None,
                status=ResponseStatus.ERROR,
                error=result["error"],
                processing_time=processing_time
            )

        return DocumentUploadResponse(
            document_id=result.get("document_id"),
            status=ResponseStatus.SUCCESS,
            chunks_created=result.get("chunks_created", 0),
            processing_time=result.get("processing_time", processing_time),
            file_size_bytes=len(content),
            page_count=result.get("page_count"),
            metadata={
                "theme": theme,
                "filename": filename
            }
        )

    except MCPAdapterError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.post("/documents/index", response_model=IndexResponse)
async def manage_index(
    request: IndexRequest,
    adapter: MCPAdapter = Depends(get_mcp_adapter)
) -> IndexResponse:
    """
    Manage the document index.

    Supported actions:
    - list: List all documents
    - stats: Get collection statistics
    - search: Search documents by metadata
    - delete: Delete a document

    All operations are forwarded to MCP Server.

    Args:
        request: Index management request

    Returns:
        IndexResponse with operation results
    """
    try:
        # Forward to MCP Server
        mcp_response = await adapter.manage_index(
            action=request.action.value,
            session_id=request.session_id,
            user_id=request.user_id,
            document_id=request.document_id,
            filters=request.filters,
            limit=request.limit,
            offset=request.offset
        )

        # Extract tool results
        tool_results = mcp_response.get("tool_results", [])
        if not tool_results:
            return IndexResponse(
                status=ResponseStatus.ERROR,
                action=request.action.value,
                error="No response from MCP Server"
            )

        result = tool_results[0].get("result", {})

        # Check for errors
        if result.get("error"):
            return IndexResponse(
                status=ResponseStatus.ERROR,
                action=request.action.value,
                error=result["error"]
            )

        # Build response based on action
        response = IndexResponse(
            status=ResponseStatus.SUCCESS,
            action=request.action.value
        )

        if request.action.value == "list":
            docs = result.get("documents", [])
            response.documents = [
                DocumentInfo(
                    document_id=d.get("document_id", ""),
                    filename=d.get("filename"),
                    upload_date=d.get("upload_date"),
                    theme=d.get("theme", "general")
                ) for d in docs
            ]
            response.count = len(docs)
            response.limit = request.limit
            response.offset = request.offset

        elif request.action.value == "stats":
            stats = result.get("stats", {})
            response.stats = CollectionStats(
                collection_name=stats.get("collection_name", "knowledge_base"),
                total_chunks=stats.get("total_chunks", 0),
                unique_documents=stats.get("unique_documents", 0),
                distance_metric=stats.get("distance_metric", "cosine"),
                persist_directory=stats.get("persist_directory")
            )

        elif request.action.value == "search":
            docs = result.get("documents", [])
            response.documents = [
                DocumentInfo(
                    document_id=d.get("document_id", ""),
                    filename=d.get("filename"),
                    theme=d.get("theme", "general")
                ) for d in docs
            ]
            response.count = len(docs)
            response.filters = request.filters

        elif request.action.value == "delete":
            response.document_id = request.document_id
            response.chunks_deleted = result.get("chunks_deleted", 0)

        return response

    except MCPAdapterError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Index operation failed: {str(e)}")


@router.get("/documents", response_model=IndexResponse)
async def list_documents(
    limit: int = 100,
    offset: int = 0,
    adapter: MCPAdapter = Depends(get_mcp_adapter)
) -> IndexResponse:
    """
    List all documents in the knowledge base.

    Convenience endpoint that wraps the index management action.

    Args:
        limit: Maximum documents to return
        offset: Pagination offset

    Returns:
        IndexResponse with document list
    """
    request = IndexRequest(action="list", limit=limit, offset=offset)
    return await manage_index(request, adapter)
