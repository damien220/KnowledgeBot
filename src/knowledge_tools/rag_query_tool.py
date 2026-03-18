"""
Knowledge Tools - RAG Query Tool

This MCP tool implements RAG (Retrieval-Augmented Generation) query processing
for knowledge retrieval and answer generation.

Strategy Documentation: See docs/ARCHITECTURE.md - Section "RAG Query Strategies"
- Base Strategy: Simple vector similarity + LLM generation (implemented)
- Advanced Strategies: Hybrid search, re-ranking, query expansion (future)

Core Dependencies:
- Inherits from MCP Server's tools/base.py BaseTool
- Uses RAG engine modules (embeddings, vector_store, llm_client)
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

# Import RAG engine components
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from rag_engine.embeddings import get_embedding_service
from rag_engine.vector_store import get_vector_store, Chunk
from rag_engine.llm_client import get_llm_client


class RAGQueryTool(BaseTool):
    """
    MCP tool for RAG-based knowledge queries.

    This tool implements the base RAG strategy:
    1. Generate query embedding
    2. Retrieve similar chunks from vector store
    3. Construct context from retrieved chunks
    4. Generate answer using LLM
    5. Format response with citations

    Strategy: Base - Vector Similarity + LLM Generation
    See docs/ARCHITECTURE.md for advanced strategies (hybrid search, re-ranking, etc.)

    Attributes:
        embedding_service: Embedding generation service
        vector_store: Vector database interface
        llm_client: LLM client (online or offline)
        config: MCP configuration
        logger: MCP logger
    """

    def __init__(self):
        """Initialize the RAG Query Tool."""
        super().__init__()

        # Initialize MCP core
        self.config = MCPConfig()
        self.logger = MCPLogger()

        self.logger.info("Initializing RAGQueryTool")

        # Initialize RAG components
        try:
            self.embedding_service = get_embedding_service()
            self.vector_store = get_vector_store()
            self.llm_client = get_llm_client()

            self.logger.info("RAGQueryTool initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize RAGQueryTool: {str(e)}")
            raise

    def get_name(self) -> str:
        """Get the tool name."""
        return "rag_query"

    def get_description(self) -> str:
        """Get the tool description."""
        return (
            "Query the knowledge base using RAG (Retrieval-Augmented Generation). "
            "Retrieves relevant document chunks and generates accurate answers based "
            "on the retrieved context. Supports filtering by theme/domain."
        )

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get the tool's parameter schema."""
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The user's question or query"
                },
                "theme": {
                    "type": "string",
                    "description": "Optional knowledge domain/theme to filter results (e.g., 'hr_policies', 'engineering')"
                },
                "max_chunks": {
                    "type": "integer",
                    "description": "Maximum number of chunks to retrieve (default: 5)",
                    "default": 5
                },
                "include_citations": {
                    "type": "boolean",
                    "description": "Whether to include source citations (default: true)",
                    "default": True
                }
            },
            "required": ["query"]
        }

    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Execute the RAG query.

        This implements the base RAG strategy. Future implementations can add:
        - Hybrid search (vector + keyword)
        - Re-ranking with cross-encoder
        - Query expansion
        - Multi-hop reasoning

        Args:
            query: User's question
            theme: Optional theme filter
            max_chunks: Maximum chunks to retrieve
            include_citations: Whether to include citations

        Returns:
            Dictionary with:
                - answer: Generated answer
                - citations: List of source references
                - confidence: Answer confidence score (optional)
                - chunks_used: Number of chunks used
                - error: Error message if failed
        """
        query = kwargs.get("query")
        theme = kwargs.get("theme")
        max_chunks = kwargs.get("max_chunks", 5)
        include_citations = kwargs.get("include_citations", True)

        self.logger.info(f"Executing RAG query: '{query[:50]}...', theme={theme}")

        try:
            # Step 1: Generate query embedding
            self.logger.info("Generating query embedding")
            query_embedding = await self.embedding_service.embed_text(query)

            # Step 2: Retrieve similar chunks from vector store
            self.logger.info(f"Searching vector store for top {max_chunks} chunks")
            filters = {"theme": theme} if theme else None
            retrieved_chunks = await self.vector_store.search(
                query_embedding=query_embedding,
                top_k=max_chunks,
                filters=filters
            )

            if not retrieved_chunks:
                self.logger.warning("No relevant chunks found")
                return {
                    "answer": "I cannot answer this question as I don't have relevant information in the knowledge base.",
                    "citations": [],
                    "chunks_used": 0,
                    "error": None
                }

            self.logger.info(f"Retrieved {len(retrieved_chunks)} chunks")

            # Step 3: Construct context from retrieved chunks
            context = self._build_context(retrieved_chunks)

            # Step 4: Generate answer using LLM
            self.logger.info("Generating answer with LLM")
            answer = await self.llm_client.generate(
                prompt=query,
                context=context
            )

            # Step 5: Format citations
            citations = []
            if include_citations:
                citations = self._format_citations(retrieved_chunks)

            result = {
                "answer": answer,
                "citations": citations,
                "chunks_used": len(retrieved_chunks),
                "error": None
            }

            self.logger.info("RAG query executed successfully")
            return result

        except Exception as e:
            self.logger.error(f"RAG query failed: {str(e)}")
            return {
                "answer": "",
                "citations": [],
                "chunks_used": 0,
                "error": str(e)
            }

    def _build_context(self, chunks: List[Chunk]) -> str:
        """
        Build context string from retrieved chunks.

        Args:
            chunks: Retrieved chunks

        Returns:
            Formatted context string
        """
        context_parts = []

        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.metadata
            doc_id = metadata.get("document_id", "unknown")
            filename = metadata.get("filename", "unknown")
            page = metadata.get("page_number", "N/A")

            # Format chunk with source information
            context_part = (
                f"[Source {i}: {filename}, Page {page}]\n"
                f"{chunk.text}\n"
            )
            context_parts.append(context_part)

        return "\n---\n".join(context_parts)

    def _format_citations(self, chunks: List[Chunk]) -> List[Dict[str, Any]]:
        """
        Format citations from retrieved chunks.

        Args:
            chunks: Retrieved chunks

        Returns:
            List of citation dictionaries
        """
        citations = []

        for chunk in chunks:
            metadata = chunk.metadata
            citation = {
                "document_id": metadata.get("document_id"),
                "filename": metadata.get("filename"),
                "page_number": metadata.get("page_number"),
                "chunk_id": chunk.id,
                "similarity_score": round(chunk.score, 3) if chunk.score else None,
                "text_preview": chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            }
            citations.append(citation)

        return citations
