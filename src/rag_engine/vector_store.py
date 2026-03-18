"""
RAG Engine - Vector Store Module

This module provides an interface to ChromaDB for vector storage and retrieval.
It implements the base vector store strategy with support for future advanced
strategies.

Strategy Documentation: See docs/ARCHITECTURE.md - Section "Vector Store Strategies"
- Base Strategy: Simple cosine similarity search (implemented)
- Advanced Strategies: Hybrid search, MMR, re-ranking (future)

Core Dependencies:
- Uses MCP Server's core/config.py for configuration management
- Uses MCP Server's core/logger.py for centralized logging
"""

import os
import sys
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import uuid

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

import chromadb
from chromadb.config import Settings
from core.config import MCPConfig
from core.logger import MCPLogger


@dataclass
class Chunk:
    """
    Represents a text chunk with metadata.

    Attributes:
        id: Unique identifier for the chunk
        text: The actual text content
        embedding: Vector embedding of the text
        metadata: Additional metadata (document_id, page, etc.)
        score: Similarity score (populated during search)
    """
    id: str
    text: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = None
    score: Optional[float] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class VectorStore:
    """
    ChromaDB-based vector store for embedding storage and retrieval.

    This is the base implementation using simple cosine similarity search.
    Future versions can implement advanced strategies like hybrid search,
    maximal marginal relevance (MMR), or re-ranking.

    Strategy: Base - Cosine Similarity Search
    See docs/ARCHITECTURE.md for other strategies.

    Attributes:
        client: ChromaDB client instance
        collection: ChromaDB collection for storing vectors
        config: MCP configuration instance
        logger: MCP logger instance
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the VectorStore.

        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory for persistent storage
            config: MCP configuration instance
            logger: MCP logger instance
        """
        # Initialize MCP core modules
        self.config = config or MCPConfig()
        self.logger = logger or MCPLogger()

        # Get configuration
        self.persist_directory = persist_directory or self.config.get(
            "CHROMA_PERSIST_DIRECTORY",
            default="./data/vector_db"
        )
        self.collection_name = collection_name or self.config.get(
            "CHROMA_COLLECTION_NAME",
            default="knowledge_base"
        )
        self.distance_metric = self.config.get(
            "CHROMA_DISTANCE_METRIC",
            default="cosine"
        )

        self.logger.info(
            f"Initializing VectorStore: collection={self.collection_name}, "
            f"persist_dir={self.persist_directory}"
        )

        # Ensure persist directory exists
        os.makedirs(self.persist_directory, exist_ok=True)

        # Initialize ChromaDB client
        try:
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )

            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.distance_metric}
            )

            self.logger.info(
                f"Successfully initialized vector store. "
                f"Collection count: {self.collection.count()}"
            )

        except Exception as e:
            self.logger.error(f"Failed to initialize vector store: {str(e)}")
            raise

    async def add_documents(
        self,
        chunks: List[Chunk],
        embeddings: Optional[List[List[float]]] = None
    ) -> List[str]:
        """
        Add document chunks to the vector store.

        Args:
            chunks: List of Chunk objects to add
            embeddings: Pre-computed embeddings (optional, uses chunk.embedding if None)

        Returns:
            List of chunk IDs that were added

        Raises:
            ValueError: If chunks list is empty or embeddings mismatch
            Exception: If addition fails
        """
        if not chunks:
            raise ValueError("Chunks list cannot be empty")

        # Use provided embeddings or extract from chunks
        if embeddings is None:
            embeddings = [chunk.embedding for chunk in chunks]

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")

        # Validate embeddings
        for i, emb in enumerate(embeddings):
            if emb is None:
                raise ValueError(f"Chunk {i} has no embedding")

        self.logger.info(f"Adding {len(chunks)} chunks to vector store")

        try:
            # Prepare data for ChromaDB
            ids = [chunk.id for chunk in chunks]
            documents = [chunk.text for chunk in chunks]
            metadatas = []

            for chunk in chunks:
                metadata = chunk.metadata.copy() if chunk.metadata else {}
                # Add timestamp if not present
                if "timestamp" not in metadata:
                    metadata["timestamp"] = datetime.utcnow().isoformat()
                metadatas.append(metadata)

            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )

            self.logger.info(
                f"Successfully added {len(ids)} chunks. "
                f"Total collection count: {self.collection.count()}"
            )

            return ids

        except Exception as e:
            self.logger.error(f"Failed to add documents: {str(e)}")
            raise

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Chunk]:
        """
        Search for similar chunks using vector similarity.

        Strategy: Base - Simple cosine similarity search
        See docs/ARCHITECTURE.md for advanced search strategies (hybrid, MMR, etc.)

        Args:
            query_embedding: Query vector embedding
            top_k: Number of results to return
            filters: Metadata filters (e.g., {"document_id": "doc123"})
            similarity_threshold: Minimum similarity score (0.0 to 1.0)

        Returns:
            List of Chunk objects sorted by similarity (descending)

        Raises:
            ValueError: If query_embedding is empty
            Exception: If search fails
        """
        if not query_embedding:
            raise ValueError("Query embedding cannot be empty")

        # Get threshold from config if not provided
        if similarity_threshold is None:
            similarity_threshold = self.config.get_float(
                "RAG_SIMILARITY_THRESHOLD",
                default=0.6
            )

        self.logger.info(
            f"Searching vector store: top_k={top_k}, "
            f"threshold={similarity_threshold}, filters={filters}"
        )

        try:
            # Query ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filters,
                include=["documents", "metadatas", "distances"]
            )

            # Convert results to Chunk objects
            chunks = []
            if results and results["ids"] and len(results["ids"]) > 0:
                for i in range(len(results["ids"][0])):
                    chunk_id = results["ids"][0][i]
                    text = results["documents"][0][i]
                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i]

                    # Convert distance to similarity score (for cosine: 1 - distance)
                    if self.distance_metric == "cosine":
                        score = 1.0 - distance
                    else:
                        score = 1.0 / (1.0 + distance)  # Generic conversion

                    # Apply similarity threshold
                    if score >= similarity_threshold:
                        chunks.append(Chunk(
                            id=chunk_id,
                            text=text,
                            metadata=metadata,
                            score=score
                        ))

            self.logger.info(
                f"Found {len(chunks)} chunks above threshold {similarity_threshold}"
            )

            return chunks

        except Exception as e:
            self.logger.error(f"Failed to search vector store: {str(e)}")
            raise

    async def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks associated with a document.

        Args:
            document_id: ID of the document to delete

        Returns:
            Number of chunks deleted

        Raises:
            Exception: If deletion fails
        """
        self.logger.info(f"Deleting document: {document_id}")

        try:
            # Get all chunks with this document_id
            results = self.collection.get(
                where={"document_id": document_id},
                include=[]
            )

            if not results or not results["ids"]:
                self.logger.warning(f"No chunks found for document: {document_id}")
                return 0

            chunk_ids = results["ids"]

            # Delete chunks
            self.collection.delete(ids=chunk_ids)

            self.logger.info(f"Deleted {len(chunk_ids)} chunks for document {document_id}")

            return len(chunk_ids)

        except Exception as e:
            self.logger.error(f"Failed to delete document: {str(e)}")
            raise

    async def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store collection.

        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()

            # Get sample metadata to analyze
            sample = self.collection.peek(limit=100)
            document_ids = set()
            if sample and sample["metadatas"]:
                for metadata in sample["metadatas"]:
                    if "document_id" in metadata:
                        document_ids.add(metadata["document_id"])

            stats = {
                "collection_name": self.collection_name,
                "total_chunks": count,
                "unique_documents": len(document_ids),
                "distance_metric": self.distance_metric,
                "persist_directory": self.persist_directory
            }

            return stats

        except Exception as e:
            self.logger.error(f"Failed to get collection stats: {str(e)}")
            raise

    async def list_documents(
        self,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        List all documents in the vector store.

        Args:
            limit: Maximum number of documents to return
            offset: Offset for pagination

        Returns:
            List of document metadata dictionaries
        """
        try:
            # Get all chunks
            results = self.collection.get(
                limit=limit,
                offset=offset,
                include=["metadatas"]
            )

            # Extract unique documents
            documents_map = {}
            if results and results["metadatas"]:
                for metadata in results["metadatas"]:
                    doc_id = metadata.get("document_id")
                    if doc_id and doc_id not in documents_map:
                        documents_map[doc_id] = {
                            "document_id": doc_id,
                            "filename": metadata.get("filename"),
                            "upload_date": metadata.get("timestamp"),
                            "theme": metadata.get("theme", "general")
                        }

            return list(documents_map.values())

        except Exception as e:
            self.logger.error(f"Failed to list documents: {str(e)}")
            raise

    def reset_collection(self):
        """
        Reset (delete all data from) the collection.

        WARNING: This is destructive and cannot be undone.
        """
        self.logger.warning(f"Resetting collection: {self.collection_name}")
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.distance_metric}
            )
            self.logger.info("Collection reset successful")
        except Exception as e:
            self.logger.error(f"Failed to reset collection: {str(e)}")
            raise


# Singleton instance for reuse
_vector_store_instance: Optional[VectorStore] = None


def get_vector_store(
    collection_name: Optional[str] = None,
    force_new: bool = False
) -> VectorStore:
    """
    Get or create a singleton VectorStore instance.

    Args:
        collection_name: Collection name (creates new instance if different)
        force_new: Force creation of new instance

    Returns:
        VectorStore instance
    """
    global _vector_store_instance

    if force_new or _vector_store_instance is None:
        _vector_store_instance = VectorStore(collection_name=collection_name)
    elif collection_name and collection_name != _vector_store_instance.collection_name:
        _vector_store_instance = VectorStore(collection_name=collection_name)

    return _vector_store_instance
