"""
API Client for Knowledge Bot UI.

Communicates with the FastAPI backend to perform document operations,
queries, and health checks.
"""

import httpx
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum
import asyncio


class ConnectionStatus(Enum):
    """Connection status for services."""
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    DEGRADED = "degraded"
    UNKNOWN = "unknown"


@dataclass
class ServiceStatus:
    """Status of a service."""
    name: str
    status: ConnectionStatus
    message: Optional[str] = None
    latency_ms: Optional[float] = None


@dataclass
class HealthStatus:
    """Overall health status."""
    api_status: ServiceStatus
    mcp_status: ServiceStatus
    llm_status: ServiceStatus


class APIClient:
    """
    HTTP client for communicating with the Knowledge Bot FastAPI backend.

    All document processing happens on the backend - the UI only sends
    requests and displays responses.
    """

    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize the API client.

        Args:
            base_url: Base URL of the FastAPI backend
        """
        self.base_url = base_url.rstrip("/")
        self.api_prefix = "/api/v1"
        self.timeout = httpx.Timeout(60.0, connect=10.0)

    def _get_url(self, endpoint: str) -> str:
        """Build full URL for an endpoint."""
        return f"{self.base_url}{self.api_prefix}{endpoint}"

    # =========================================================================
    # Health & Status
    # =========================================================================

    def check_health(self) -> HealthStatus:
        """
        Check health of all services.

        Returns:
            HealthStatus with status of API, MCP Server, and LLM
        """
        api_status = ServiceStatus(
            name="API",
            status=ConnectionStatus.UNKNOWN
        )
        mcp_status = ServiceStatus(
            name="MCP Server",
            status=ConnectionStatus.UNKNOWN
        )
        llm_status = ServiceStatus(
            name="LLM",
            status=ConnectionStatus.UNKNOWN
        )

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.get(self._get_url("/health"))

                if response.status_code == 200:
                    data = response.json()

                    # API is healthy if we got a response
                    api_status = ServiceStatus(
                        name="API",
                        status=ConnectionStatus.CONNECTED,
                        message="API is running"
                    )

                    # Check MCP status from response
                    services = data.get("services", {})
                    mcp_healthy = services.get("mcp_server", False)
                    mcp_status = ServiceStatus(
                        name="MCP Server",
                        status=ConnectionStatus.CONNECTED if mcp_healthy else ConnectionStatus.DISCONNECTED,
                        message="MCP Server connected" if mcp_healthy else "MCP Server not available"
                    )

                    # Check LLM status (placeholder - will be enhanced)
                    llm_healthy = services.get("llm", True)  # Default to true for now
                    llm_status = ServiceStatus(
                        name="LLM",
                        status=ConnectionStatus.CONNECTED if llm_healthy else ConnectionStatus.DISCONNECTED,
                        message="LLM ready" if llm_healthy else "LLM not configured"
                    )
                else:
                    api_status = ServiceStatus(
                        name="API",
                        status=ConnectionStatus.DEGRADED,
                        message=f"API returned status {response.status_code}"
                    )

        except httpx.ConnectError:
            api_status = ServiceStatus(
                name="API",
                status=ConnectionStatus.DISCONNECTED,
                message="Cannot connect to API server"
            )
            mcp_status = ServiceStatus(
                name="MCP Server",
                status=ConnectionStatus.UNKNOWN,
                message="API not available"
            )
            llm_status = ServiceStatus(
                name="LLM",
                status=ConnectionStatus.UNKNOWN,
                message="API not available"
            )
        except Exception as e:
            api_status = ServiceStatus(
                name="API",
                status=ConnectionStatus.DISCONNECTED,
                message=str(e)
            )

        return HealthStatus(
            api_status=api_status,
            mcp_status=mcp_status,
            llm_status=llm_status
        )

    # =========================================================================
    # Query Operations
    # =========================================================================

    def send_query(
        self,
        query: str,
        theme: Optional[str] = None,
        max_chunks: int = 5,
        include_citations: bool = True,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Send a query to the RAG system.

        Args:
            query: The question to ask
            theme: Knowledge domain filter
            max_chunks: Maximum chunks to retrieve
            include_citations: Whether to include source citations
            session_id: Session identifier
            user_id: User identifier

        Returns:
            Query response with answer and citations
        """
        payload = {
            "query": query,
            "max_chunks": max_chunks,
            "include_citations": include_citations
        }

        if theme:
            payload["theme"] = theme
        if session_id:
            payload["session_id"] = session_id
        if user_id:
            payload["user_id"] = user_id

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    self._get_url("/query"),
                    json=payload
                )

                if response.status_code == 200:
                    return response.json()
                else:
                    return {
                        "status": "error",
                        "error": f"API returned status {response.status_code}",
                        "answer": None
                    }

        except httpx.ConnectError:
            return {
                "status": "error",
                "error": "Cannot connect to API server",
                "answer": None
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "answer": None
            }

    # =========================================================================
    # Document Operations
    # =========================================================================

    def upload_document(
        self,
        file_path: str,
        filename: str,
        theme: str = "general",
        metadata: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Upload a document for processing.

        Args:
            file_path: Path to the file to upload
            filename: Original filename
            theme: Knowledge domain
            metadata: Additional metadata
            session_id: Session identifier
            user_id: User identifier

        Returns:
            Upload response with document_id and status
        """
        try:
            with open(file_path, "rb") as f:
                files = {"file": (filename, f, "application/pdf")}
                data = {
                    "theme": theme
                }

                if metadata:
                    data["metadata"] = str(metadata)
                if session_id:
                    data["session_id"] = session_id
                if user_id:
                    data["user_id"] = user_id

                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        self._get_url("/documents/upload"),
                        files=files,
                        data=data
                    )

                    if response.status_code == 200:
                        return response.json()
                    else:
                        return {
                            "status": "error",
                            "error": f"Upload failed with status {response.status_code}"
                        }

        except FileNotFoundError:
            return {
                "status": "error",
                "error": f"File not found: {file_path}"
            }
        except httpx.ConnectError:
            return {
                "status": "error",
                "error": "Cannot connect to API server"
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }

    def upload_document_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        content_type: str = "application/pdf",
        theme: str = "general",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Upload a document from bytes (for Streamlit file uploader).

        Args:
            file_bytes: File content as bytes
            filename: Original filename
            content_type: MIME type of the file
            theme: Knowledge domain
            session_id: Session identifier
            user_id: User identifier

        Returns:
            Upload response with document_id and status
        """
        try:
            files = {"file": (filename, file_bytes, content_type)}
            data = {"theme": theme}

            if session_id:
                data["session_id"] = session_id
            if user_id:
                data["user_id"] = user_id

            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    self._get_url("/documents/upload"),
                    files=files,
                    data=data
                )

                if response.status_code == 200:
                    return response.json()
                else:
                    error_detail = ""
                    try:
                        error_detail = response.json().get("detail", "")
                    except:
                        pass
                    return {
                        "status": "error",
                        "error": f"Upload failed: {error_detail or response.status_code}"
                    }

        except httpx.ConnectError:
            return {
                "status": "error",
                "error": "Cannot connect to API server"
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }

    def list_documents(
        self,
        limit: int = 100,
        offset: int = 0,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        List all documents in the index.

        Args:
            limit: Maximum number of documents to return
            offset: Pagination offset
            session_id: Session identifier
            user_id: User identifier

        Returns:
            List of documents with metadata
        """
        try:
            params = {
                "limit": limit,
                "offset": offset
            }

            if session_id:
                params["session_id"] = session_id
            if user_id:
                params["user_id"] = user_id

            with httpx.Client(timeout=self.timeout) as client:
                response = client.get(
                    self._get_url("/documents"),
                    params=params
                )

                if response.status_code == 200:
                    return response.json()
                else:
                    return {
                        "status": "error",
                        "error": f"Failed to list documents: {response.status_code}",
                        "documents": []
                    }

        except httpx.ConnectError:
            return {
                "status": "error",
                "error": "Cannot connect to API server",
                "documents": []
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "documents": []
            }

    def get_index_stats(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get statistics about the document index.

        Args:
            session_id: Session identifier
            user_id: User identifier

        Returns:
            Index statistics
        """
        try:
            payload = {
                "action": "stats"
            }

            if session_id:
                payload["session_id"] = session_id
            if user_id:
                payload["user_id"] = user_id

            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    self._get_url("/documents/index"),
                    json=payload
                )

                if response.status_code == 200:
                    return response.json()
                else:
                    return {
                        "status": "error",
                        "error": f"Failed to get stats: {response.status_code}"
                    }

        except httpx.ConnectError:
            return {
                "status": "error",
                "error": "Cannot connect to API server"
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }

    def delete_document(
        self,
        document_id: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Delete a document from the index.

        Args:
            document_id: ID of the document to delete
            session_id: Session identifier
            user_id: User identifier

        Returns:
            Deletion status
        """
        try:
            payload = {
                "action": "delete",
                "document_id": document_id
            }

            if session_id:
                payload["session_id"] = session_id
            if user_id:
                payload["user_id"] = user_id

            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    self._get_url("/documents/index"),
                    json=payload
                )

                if response.status_code == 200:
                    return response.json()
                else:
                    return {
                        "status": "error",
                        "error": f"Failed to delete document: {response.status_code}"
                    }

        except httpx.ConnectError:
            return {
                "status": "error",
                "error": "Cannot connect to API server"
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }


# Singleton instance for easy import
_client: Optional[APIClient] = None


def get_client(base_url: str = "http://localhost:8000") -> APIClient:
    """Get or create the API client singleton."""
    global _client
    if _client is None or _client.base_url != base_url:
        _client = APIClient(base_url)
    return _client
