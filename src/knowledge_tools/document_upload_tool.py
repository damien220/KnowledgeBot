"""
Knowledge Tools - Document Upload Tool

This MCP tool handles document upload, processing, chunking, and indexing
into the vector database.

Keeps implementation simple and supports multiple file types (PDF, DOCX, TXT, etc.)

Core Dependencies:
- Inherits from MCP Server's tools/base.py BaseTool
- Uses document processors (PDF, and extendable to others)
- Uses RAG engine modules (chunking, embeddings, vector_store)
- Uses MCP Server's core/config.py and core/logger.py
"""

import os
import sys
import uuid
import shutil
from typing import Dict, Any, Optional
from pathlib import Path
import asyncio

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from tools.base import BaseTool
from core.logger import MCPLogger
from core.config import MCPConfig

# Import document processors and RAG components
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from document_processors.pdf_processor import get_pdf_processor
from rag_engine.chunking import get_chunking_strategy
from rag_engine.embeddings import get_embedding_service
from rag_engine.vector_store import get_vector_store, Chunk


class DocumentUploadTool(BaseTool):
    """
    MCP tool for document upload and indexing.

    This tool handles the complete document ingestion pipeline:
    1. Save uploaded file to storage
    2. Process document (extract text and metadata)
    3. Chunk text into semantic segments
    4. Generate embeddings for chunks
    5. Store chunks and embeddings in vector database

    Simple implementation with support for multiple file types.

    Attributes:
        pdf_processor: PDF document processor
        chunking_strategy: Text chunking strategy
        embedding_service: Embedding generation service
        vector_store: Vector database interface
        config: MCP configuration
        logger: MCP logger
        storage_path: Path to store uploaded documents
    """

    def __init__(self):
        """Initialize the Document Upload Tool."""
        super().__init__()

        # Initialize MCP core
        self.config = MCPConfig()
        self.logger = MCPLogger()

        self.logger.info("Initializing DocumentUploadTool")

        # Get storage path
        self.storage_path = self.config.get("DOCUMENT_STORAGE_PATH", default="./data/documents")
        os.makedirs(self.storage_path, exist_ok=True)

        # Initialize components
        try:
            self.pdf_processor = get_pdf_processor()
            self.chunking_strategy = get_chunking_strategy(strategy="fixed")
            self.embedding_service = get_embedding_service()
            self.vector_store = get_vector_store()

            # Track supported file types (extensible for future)
            self.supported_extensions = ['.pdf', '.PDF']

            self.logger.info(
                f"DocumentUploadTool initialized successfully. "
                f"Storage: {self.storage_path}, "
                f"Supported: {self.supported_extensions}"
            )
        except Exception as e:
            self.logger.error(f"Failed to initialize DocumentUploadTool: {str(e)}")
            raise

    def get_name(self) -> str:
        """Get the tool name."""
        return "document_upload"

    def get_description(self) -> str:
        """Get the tool description."""
        return (
            "Upload and index documents into the knowledge base. "
            "Supports PDF files (extensible to DOCX, TXT, MD, etc.). "
            "Processes documents, extracts text, chunks into segments, "
            "generates embeddings, and stores in vector database."
        )

    def get_parameters_schema(self) -> Dict[str, Any]:
        """Get the tool's parameter schema."""
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the document file to upload"
                },
                "filename": {
                    "type": "string",
                    "description": "Original filename (optional, derived from path if not provided)"
                },
                "theme": {
                    "type": "string",
                    "description": "Knowledge domain/theme for this document (default: 'general')"
                },
                "metadata": {
                    "type": "object",
                    "description": "Additional custom metadata (optional)"
                }
            },
            "required": ["file_path"]
        }

    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Execute document upload and indexing.

        Args:
            file_path: Path to document file
            filename: Original filename (optional)
            theme: Knowledge domain
            metadata: Additional metadata

        Returns:
            Dictionary with:
                - document_id: Unique document ID
                - status: Success/failure status
                - chunks_created: Number of chunks created
                - processing_time: Processing duration
                - error: Error message if failed
        """
        file_path = kwargs.get("file_path")
        filename = kwargs.get("filename") or os.path.basename(file_path)
        theme = kwargs.get("theme", "general")
        custom_metadata = kwargs.get("metadata", {})

        self.logger.info(f"Uploading document: {filename}, theme={theme}")

        try:
            import time
            start_time = time.time()

            # Step 1: Validate file
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

            file_ext = Path(file_path).suffix
            if file_ext not in self.supported_extensions:
                raise ValueError(
                    f"Unsupported file type: {file_ext}. "
                    f"Supported: {self.supported_extensions}"
                )

            # Step 2: Generate document ID and save file
            document_id = self._generate_document_id(filename)
            saved_path = await self._save_file(file_path, document_id, file_ext)
            self.logger.info(f"File saved: {saved_path}")

            # Step 3: Process document (extract text and metadata)
            self.logger.info("Processing document")
            processed_doc = await self.pdf_processor.process(saved_path)

            if not processed_doc.is_success():
                raise Exception(f"Document processing failed: {processed_doc.error}")

            # Step 4: Chunk text
            self.logger.info("Chunking document text")
            chunks = self.chunking_strategy.chunk_text(
                text=processed_doc.text,
                document_id=document_id,
                filename=filename,
                theme=theme,
                custom=custom_metadata
            )

            if not chunks:
                raise Exception("No chunks created from document")

            self.logger.info(f"Created {len(chunks)} chunks")

            # Step 5: Generate embeddings for chunks
            self.logger.info("Generating embeddings")
            chunk_texts = [chunk.text for chunk in chunks]
            embeddings = await self.embedding_service.embed_batch(chunk_texts)

            # Step 6: Convert to Chunk format for vector store
            vector_chunks = []
            for chunk, embedding in zip(chunks, embeddings):
                vector_chunk = Chunk(
                    id=chunk.id,
                    text=chunk.text,
                    embedding=embedding,
                    metadata=chunk.metadata.to_dict()
                )
                vector_chunks.append(vector_chunk)

            # Step 7: Store in vector database
            self.logger.info("Storing chunks in vector database")
            chunk_ids = await self.vector_store.add_documents(
                chunks=vector_chunks,
                embeddings=embeddings
            )

            processing_time = time.time() - start_time

            result = {
                "document_id": document_id,
                "status": "success",
                "chunks_created": len(chunk_ids),
                "processing_time": round(processing_time, 2),
                "file_size_bytes": processed_doc.metadata.get("file_size_bytes"),
                "page_count": processed_doc.metadata.get("page_count"),
                "error": None
            }

            self.logger.info(
                f"Document uploaded successfully: {document_id}, "
                f"{len(chunk_ids)} chunks, {processing_time:.2f}s"
            )

            return result

        except Exception as e:
            self.logger.error(f"Document upload failed: {str(e)}")
            return {
                "document_id": None,
                "status": "failed",
                "chunks_created": 0,
                "processing_time": 0,
                "error": str(e)
            }

    def _generate_document_id(self, filename: str) -> str:
        """
        Generate a unique document ID.

        Args:
            filename: Original filename

        Returns:
            Unique document ID
        """
        # Remove extension and special characters
        clean_name = Path(filename).stem
        clean_name = "".join(c if c.isalnum() else "_" for c in clean_name)
        # Add UUID for uniqueness
        doc_id = f"{clean_name}_{uuid.uuid4().hex[:8]}"
        return doc_id

    async def _save_file(self, source_path: str, document_id: str, extension: str) -> str:
        """
        Save uploaded file to storage.

        Args:
            source_path: Source file path
            document_id: Document ID
            extension: File extension

        Returns:
            Path to saved file
        """
        destination_filename = f"{document_id}{extension}"
        destination_path = os.path.join(self.storage_path, destination_filename)

        # Copy file to storage (async)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            shutil.copy2,
            source_path,
            destination_path
        )

        return destination_path


# Extension point for future file types:
# - DOCX: Add docx_processor and extend supported_extensions
# - TXT/MD: Add text_processor (simple)
# - HTML: Add html_processor with beautifulsoup
# - CSV/Excel: Add tabular_processor
