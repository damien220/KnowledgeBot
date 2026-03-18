"""
Knowledge Tools - Knowledge Index Tool

This MCP tool provides knowledge base index management capabilities including
listing documents, viewing statistics, searching, and deleting documents.

Strategy Documentation: See docs/ARCHITECTURE.md - Section "Index Management Strategies"
- Base Strategy: Simple CRUD operations (implemented)
- Advanced Strategies: Full-text search, semantic filtering, batch operations (future)

Core Dependencies:
- Inherits from MCP Server's tools/base.py BaseTool
- Uses vector_store for index operations
- Uses MCP Server's core/config.py and core/logger.py
"""

import os
import sys
from typing import Dict, Any, List, Optional

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from tools.base import BaseTool
from core.logger import MCPLogger
from core.config import MCPConfig

# Import vector store
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from rag_engine.vector_store import get_vector_store


class KnowledgeIndexTool(BaseTool):
    """
    MCP tool for knowledge base index management.

    This tool provides basic index management operations:
    - List documents
    - Get index statistics
    - Search documents by metadata
    - Delete documents

    Strategy: Base - Simple CRUD operations
    See docs/ARCHITECTURE.md for advanced strategies (full-text search, etc.)

    Attributes:
        vector_store: Vector database interface
        config: MCP configuration
        logger: MCP logger
    """

    def __init__(self):
        """Initialize the Knowledge Index Tool."""
        super().__init__()

        # Initialize MCP core
        self.config = MCPConfig()
        self.logger = MCPLogger()

        self.logger.info("Initializing KnowledgeIndexTool")

        # Initialize vector store
        try:
            self.vector_store = get_vector_store()
            self.logger.info("KnowledgeIndexTool initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize KnowledgeIndexTool: {str(e)}")
            raise

    def get_name(self) -> str:
        """Get the tool name."""
        return "knowledge_index"

    def get_description(self) -> str:
        """Get the tool description."""
        return (
            "Manage the knowledge base index. Supports listing documents, "
            "viewing statistics, searching by metadata, and deleting documents. "
            "Basic index management with room for advanced search capabilities."
        )

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get the tool's parameter schema."""
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "Action to perform: 'list', 'stats', 'search', 'delete'",
                    "enum": ["list", "stats", "search", "delete"]
                },
                "document_id": {
                    "type": "string",
                    "description": "Document ID (required for 'delete' action)"
                },
                "filters": {
                    "type": "object",
                    "description": "Metadata filters for 'search' action (e.g., {'theme': 'hr_policies'})"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results for 'list' action (default: 100)",
                    "default": 100
                },
                "offset": {
                    "type": "integer",
                    "description": "Offset for pagination in 'list' action (default: 0)",
                    "default": 0
                }
            },
            "required": ["action"]
        }

    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Execute index management operation.

        Args:
            action: Operation to perform (list, stats, search, delete)
            document_id: Document ID (for delete)
            filters: Metadata filters (for search)
            limit: Result limit (for list)
            offset: Result offset (for list)

        Returns:
            Dictionary with operation results
        """
        action = kwargs.get("action")

        self.logger.info(f"Executing knowledge_index action: {action}")

        try:
            if action == "list":
                return await self._list_documents(
                    limit=kwargs.get("limit", 100),
                    offset=kwargs.get("offset", 0)
                )

            elif action == "stats":
                return await self._get_stats()

            elif action == "search":
                return await self._search_documents(
                    filters=kwargs.get("filters")
                )

            elif action == "delete":
                document_id = kwargs.get("document_id")
                if not document_id:
                    return {
                        "status": "error",
                        "error": "document_id is required for delete action"
                    }
                return await self._delete_document(document_id)

            else:
                return {
                    "status": "error",
                    "error": f"Unknown action: {action}"
                }

        except Exception as e:
            self.logger.error(f"Index operation failed: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def _list_documents(self, limit: int, offset: int) -> Dict[str, Any]:
        """
        List all documents in the knowledge base.

        Args:
            limit: Maximum documents to return
            offset: Offset for pagination

        Returns:
            Dictionary with document list
        """
        self.logger.info(f"Listing documents: limit={limit}, offset={offset}")

        documents = await self.vector_store.list_documents(limit=limit, offset=offset)

        return {
            "status": "success",
            "action": "list",
            "documents": documents,
            "count": len(documents),
            "limit": limit,
            "offset": offset,
            "error": None
        }

    async def _get_stats(self) -> Dict[str, Any]:
        """
        Get knowledge base statistics.

        Returns:
            Dictionary with statistics
        """
        self.logger.info("Getting knowledge base statistics")

        stats = await self.vector_store.get_collection_stats()

        return {
            "status": "success",
            "action": "stats",
            "stats": stats,
            "error": None
        }

    async def _search_documents(self, filters: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Search documents by metadata filters.

        This is a basic implementation. Future versions can implement:
        - Full-text search across document content
        - Semantic search by natural language query
        - Advanced filtering and faceting
        - Ranking by relevance

        Args:
            filters: Metadata filters

        Returns:
            Dictionary with search results
        """
        self.logger.info(f"Searching documents with filters: {filters}")

        if not filters:
            return {
                "status": "error",
                "error": "filters parameter is required for search action"
            }

        # Use list_documents with filter capability
        # Note: This is a simple implementation; ChromaDB's get() method
        # supports metadata filtering
        documents = await self.vector_store.list_documents(limit=1000)

        # Apply filters manually (basic implementation)
        filtered_docs = []
        for doc in documents:
            match = True
            for key, value in filters.items():
                if doc.get(key) != value:
                    match = False
                    break
            if match:
                filtered_docs.append(doc)

        return {
            "status": "success",
            "action": "search",
            "documents": filtered_docs,
            "count": len(filtered_docs),
            "filters": filters,
            "error": None
        }

    async def _delete_document(self, document_id: str) -> Dict[str, Any]:
        """
        Delete a document and all its chunks from the index.

        Args:
            document_id: Document ID to delete

        Returns:
            Dictionary with deletion results
        """
        self.logger.info(f"Deleting document: {document_id}")

        chunks_deleted = await self.vector_store.delete_document(document_id)

        if chunks_deleted > 0:
            return {
                "status": "success",
                "action": "delete",
                "document_id": document_id,
                "chunks_deleted": chunks_deleted,
                "error": None
            }
        else:
            return {
                "status": "warning",
                "action": "delete",
                "document_id": document_id,
                "chunks_deleted": 0,
                "message": "Document not found or already deleted",
                "error": None
            }


# Future enhancements:
# - Batch operations (bulk delete, bulk update)
# - Document versioning and history
# - Document tags and categories
# - Advanced search with ranking
# - Document relationships and links
