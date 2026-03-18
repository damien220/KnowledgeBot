"""
Web API - Query Router

Provides RAG query endpoint. This router validates requests and forwards
them to the MCP Server - it does NOT process queries itself.

Architecture:
- Client sends query via POST /api/v1/query
- Router validates request using QueryRequest model
- Router forwards to MCP Server via mcp_adapter
- MCP Server processes query (embedding, retrieval, LLM generation)
- Router returns response to client
"""

import os
import sys
from datetime import datetime
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from fastapi import APIRouter, Depends, HTTPException

from ..mcp_adapter import get_mcp_adapter, MCPAdapter, MCPAdapterError
from ..models import (
    QueryRequest,
    QueryResponse,
    Citation,
    ResponseStatus,
    ErrorResponse
)

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(
    request: QueryRequest,
    adapter: MCPAdapter = Depends(get_mcp_adapter)
) -> QueryResponse:
    """
    Query the knowledge base using RAG.

    This endpoint ONLY validates and forwards - all processing happens in MCP Server.

    The MCP Server:
    1. Generates query embedding
    2. Retrieves similar chunks from vector store
    3. Generates answer using LLM
    4. Returns response with citations

    Args:
        request: Query request with question and options

    Returns:
        QueryResponse with answer and citations
    """
    start_time = time.time()

    try:
        # Forward to MCP Server - NO local processing
        mcp_response = await adapter.send_query(
            query=request.query,
            session_id=request.session_id,
            user_id=request.user_id,
            theme=request.theme,
            max_chunks=request.max_chunks,
            include_citations=request.include_citations
        )

        processing_time = time.time() - start_time

        # Extract tool results from MCP response
        tool_results = mcp_response.get("tool_results", [])
        if not tool_results:
            return QueryResponse(
                answer="No response from knowledge base.",
                citations=[],
                chunks_used=0,
                status=ResponseStatus.WARNING,
                processing_time=processing_time
            )

        result = tool_results[0].get("result", {})

        # Check for errors
        if result.get("error"):
            return QueryResponse(
                answer="",
                citations=[],
                chunks_used=0,
                status=ResponseStatus.ERROR,
                error=result["error"],
                processing_time=processing_time
            )

        # Build citations from MCP response
        citations = []
        for cit in result.get("citations", []):
            citations.append(Citation(
                document_id=cit.get("document_id"),
                filename=cit.get("filename"),
                page_number=cit.get("page_number"),
                chunk_id=cit.get("chunk_id"),
                similarity_score=cit.get("similarity_score"),
                text_preview=cit.get("text_preview")
            ))

        return QueryResponse(
            answer=result.get("answer", ""),
            citations=citations,
            chunks_used=result.get("chunks_used", 0),
            status=ResponseStatus.SUCCESS,
            processing_time=processing_time,
            metadata={
                "session_id": request.session_id,
                "theme": request.theme
            }
        )

    except MCPAdapterError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
