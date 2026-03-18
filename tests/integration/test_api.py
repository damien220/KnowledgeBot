"""
Integration Tests - Web API

Tests for the FastAPI web application endpoints.
These tests verify that the API correctly validates requests and
forwards them to the MCP Server.

Note: These tests mock the MCP Adapter since the MCP Server may not be running.
"""

import os
import sys
import pytest
from unittest.mock import AsyncMock, patch
from datetime import datetime

# Add paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from fastapi.testclient import TestClient


# Mock MCP Adapter before importing app
@pytest.fixture(autouse=True)
def mock_mcp_adapter():
    """Mock MCP Adapter for all tests."""
    with patch("web_api.mcp_adapter.MCPAdapter") as MockAdapter:
        instance = MockAdapter.return_value
        instance.start = AsyncMock()
        instance.stop = AsyncMock()
        instance.is_healthy = AsyncMock(return_value=True)
        instance.send_query = AsyncMock(return_value={
            "tool_results": [{
                "result": {
                    "answer": "Test answer",
                    "citations": [],
                    "chunks_used": 2,
                    "error": None
                }
            }]
        })
        instance.upload_document = AsyncMock(return_value={
            "tool_results": [{
                "result": {
                    "document_id": "test_doc_123",
                    "chunks_created": 10,
                    "processing_time": 1.5,
                    "error": None
                }
            }]
        })
        instance.manage_index = AsyncMock(return_value={
            "tool_results": [{
                "result": {
                    "documents": [
                        {"document_id": "doc1", "filename": "test.pdf", "theme": "general"}
                    ],
                    "error": None
                }
            }]
        })
        yield instance


@pytest.fixture
def client(mock_mcp_adapter):
    """Create test client."""
    from web_api.main import app
    with TestClient(app) as client:
        yield client


class TestHealthEndpoint:
    """Tests for /api/v1/health endpoint."""

    def test_health_check_basic(self, client):
        """Test basic health check."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded", "unhealthy"]
        assert "version" in data
        assert "timestamp" in data

    def test_health_check_with_details(self, client):
        """Test health check with service details."""
        response = client.get("/api/v1/health?include_details=true")
        assert response.status_code == 200
        data = response.json()
        assert "services" in data
        assert "api" in data["services"]


class TestQueryEndpoint:
    """Tests for /api/v1/query endpoint."""

    def test_query_success(self, client, mock_mcp_adapter):
        """Test successful query."""
        response = client.post("/api/v1/query", json={
            "query": "What is the vacation policy?",
            "theme": "hr",
            "max_chunks": 5
        })
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "answer" in data
        assert "citations" in data

    def test_query_validation_empty(self, client):
        """Test query validation - empty query rejected."""
        response = client.post("/api/v1/query", json={
            "query": "   "
        })
        assert response.status_code == 422  # Validation error

    def test_query_with_options(self, client, mock_mcp_adapter):
        """Test query with all options."""
        response = client.post("/api/v1/query", json={
            "query": "Test query",
            "theme": "engineering",
            "max_chunks": 10,
            "include_citations": True,
            "session_id": "test_session",
            "user_id": "test_user"
        })
        assert response.status_code == 200


class TestDocumentsEndpoint:
    """Tests for /api/v1/documents endpoints."""

    def test_list_documents(self, client, mock_mcp_adapter):
        """Test listing documents."""
        response = client.get("/api/v1/documents")
        assert response.status_code == 200
        data = response.json()
        assert data["action"] == "list"
        assert "documents" in data

    def test_index_stats(self, client, mock_mcp_adapter):
        """Test index stats action."""
        mock_mcp_adapter.manage_index.return_value = {
            "tool_results": [{
                "result": {
                    "stats": {
                        "collection_name": "knowledge_base",
                        "total_chunks": 100,
                        "unique_documents": 5,
                        "distance_metric": "cosine"
                    },
                    "error": None
                }
            }]
        }

        response = client.post("/api/v1/documents/index", json={
            "action": "stats"
        })
        assert response.status_code == 200
        data = response.json()
        assert data["action"] == "stats"

    def test_index_delete(self, client, mock_mcp_adapter):
        """Test index delete action."""
        mock_mcp_adapter.manage_index.return_value = {
            "tool_results": [{
                "result": {
                    "chunks_deleted": 10,
                    "error": None
                }
            }]
        }

        response = client.post("/api/v1/documents/index", json={
            "action": "delete",
            "document_id": "doc_to_delete"
        })
        assert response.status_code == 200


class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root(self, client):
        """Test root endpoint returns API info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data


class TestErrorHandling:
    """Tests for error handling."""

    def test_invalid_json(self, client):
        """Test invalid JSON rejected."""
        response = client.post(
            "/api/v1/query",
            content="not json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

    def test_missing_required_field(self, client):
        """Test missing required field rejected."""
        response = client.post("/api/v1/query", json={})
        assert response.status_code == 422


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
