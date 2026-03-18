"""
Web API - FastAPI Application Entry Point

This module initializes the FastAPI application that serves as the HTTP gateway
for the Knowledge Lookup Bot.

Architecture:
- main.py: HTTP entry point - handles routing, CORS, middleware
- mcp_adapter.py: Communication bridge to MCP Server
- routers/: Endpoint handlers that validate requests and forward to MCP Server

The web layer ONLY handles HTTP concerns. All data processing happens in MCP Server.
"""

import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime

# Add parent paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import get_settings
from .mcp_adapter import get_mcp_adapter, MCPAdapterError

# Import routers
from .routers import health, query, documents


# Application startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Handles startup and shutdown events for the MCP Adapter.
    """
    # Startup
    settings = get_settings()
    adapter = get_mcp_adapter()

    try:
        await adapter.start()
        print(f"✓ MCP Server started")
    except MCPAdapterError as e:
        print(f"⚠ MCP Server not started: {e}")
        # Continue anyway - some endpoints may work without MCP Server

    print(f"✓ {settings.app_name} v{settings.app_version} ready")
    print(f"  API: http://{settings.api_host}:{settings.api_port}")
    print(f"  Docs: http://{settings.api_host}:{settings.api_port}/docs")

    yield

    # Shutdown
    print("Shutting down...")
    await adapter.stop()
    print("✓ Shutdown complete")


# Create FastAPI application
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="RAG-powered team knowledge management API. Queries and document uploads are processed by the MCP Server.",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)


# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_credentials,
    allow_methods=settings.cors_methods,
    allow_headers=settings.cors_headers,
)


# Global exception handler
@app.exception_handler(MCPAdapterError)
async def mcp_adapter_exception_handler(request: Request, exc: MCPAdapterError):
    """Handle MCP Adapter errors."""
    return JSONResponse(
        status_code=503,
        content={
            "status": "error",
            "error_code": "MCP_SERVER_ERROR",
            "message": "MCP Server communication failed",
            "details": str(exc),
            "timestamp": datetime.utcnow().isoformat()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected errors."""
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error_code": "INTERNAL_ERROR",
            "message": "An unexpected error occurred",
            "details": str(exc) if settings.debug else None,
            "timestamp": datetime.utcnow().isoformat()
        }
    )


# Include routers
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(query.router, prefix="/api/v1", tags=["Query"])
app.include_router(documents.router, prefix="/api/v1", tags=["Documents"])


# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """
    Root endpoint - API information.
    """
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "description": "Knowledge Lookup Bot API",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


# Entry point for running directly
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        workers=settings.api_workers if not settings.api_reload else 1
    )
