"""
Document Processors - Base Processor Module

This module provides the abstract base class for all document processors.
All document type processors (PDF, DOCX, TXT, etc.) must inherit from this class.

Core Dependencies:
- Uses MCP Server's core/config.py for configuration management
- Uses MCP Server's core/logger.py for centralized logging
"""

import os
import sys
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from core.config import MCPConfig
from core.logger import MCPLogger


@dataclass
class ProcessedDocument:
    """
    Represents a processed document with extracted content and metadata.

    Attributes:
        text: Extracted text content
        metadata: Document metadata (author, title, pages, etc.)
        file_path: Path to the original file
        processor_name: Name of the processor used
        processing_time: Time taken to process (seconds)
        error: Error message if processing failed
    """
    text: str
    metadata: Dict[str, Any]
    file_path: str
    processor_name: str
    processing_time: float
    error: Optional[str] = None

    def is_success(self) -> bool:
        """Check if processing was successful."""
        return self.error is None and bool(self.text.strip())


class BaseDocumentProcessor(ABC):
    """
    Abstract base class for document processors.

    All document processors must inherit from this class and implement
    the extract_text and extract_metadata methods.

    Attributes:
        config: MCP configuration instance
        logger: MCP logger instance
        supported_extensions: List of file extensions this processor supports
    """

    def __init__(
        self,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the document processor.

        Args:
            config: MCP configuration instance
            logger: MCP logger instance
        """
        self.config = config or MCPConfig()
        self.logger = logger or MCPLogger()
        self.supported_extensions = self._get_supported_extensions()

        self.logger.info(
            f"Initialized {self.__class__.__name__} "
            f"for extensions: {self.supported_extensions}"
        )

    @abstractmethod
    def _get_supported_extensions(self) -> list[str]:
        """
        Get list of supported file extensions.

        Returns:
            List of extensions (e.g., ['.pdf', '.PDF'])

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError("Subclasses must implement _get_supported_extensions")

    @abstractmethod
    async def extract_text(self, file_path: str) -> str:
        """
        Extract text content from the document.

        Args:
            file_path: Path to the document file

        Returns:
            Extracted text content

        Raises:
            FileNotFoundError: If file does not exist
            ValueError: If file format is invalid
            Exception: If extraction fails
        """
        raise NotImplementedError("Subclasses must implement extract_text method")

    @abstractmethod
    async def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """
        Extract metadata from the document.

        Args:
            file_path: Path to the document file

        Returns:
            Dictionary with metadata (author, title, pages, etc.)

        Raises:
            FileNotFoundError: If file does not exist
            Exception: If metadata extraction fails
        """
        raise NotImplementedError("Subclasses must implement extract_metadata method")

    async def process(self, file_path: str) -> ProcessedDocument:
        """
        Process a document: extract text and metadata.

        This is the main entry point for document processing.

        Args:
            file_path: Path to the document file

        Returns:
            ProcessedDocument with text, metadata, and processing info

        Raises:
            FileNotFoundError: If file does not exist
            ValueError: If file extension is not supported
        """
        # Validate file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Validate extension
        file_ext = Path(file_path).suffix
        if file_ext not in self.supported_extensions:
            raise ValueError(
                f"Unsupported file extension: {file_ext}. "
                f"Supported: {self.supported_extensions}"
            )

        self.logger.info(f"Processing document: {file_path}")
        start_time = datetime.utcnow()

        try:
            # Extract text and metadata
            text = await self.extract_text(file_path)
            metadata = await self.extract_metadata(file_path)

            # Add processing timestamp
            metadata["processed_at"] = datetime.utcnow().isoformat()
            metadata["file_size_bytes"] = os.path.getsize(file_path)
            metadata["file_extension"] = file_ext

            # Calculate processing time
            end_time = datetime.utcnow()
            processing_time = (end_time - start_time).total_seconds()

            self.logger.info(
                f"Successfully processed document: {file_path}, "
                f"text_length={len(text)}, time={processing_time:.2f}s"
            )

            return ProcessedDocument(
                text=text,
                metadata=metadata,
                file_path=file_path,
                processor_name=self.__class__.__name__,
                processing_time=processing_time
            )

        except Exception as e:
            end_time = datetime.utcnow()
            processing_time = (end_time - start_time).total_seconds()

            self.logger.error(f"Failed to process document {file_path}: {str(e)}")

            return ProcessedDocument(
                text="",
                metadata={
                    "error": str(e),
                    "file_extension": file_ext,
                    "processed_at": datetime.utcnow().isoformat()
                },
                file_path=file_path,
                processor_name=self.__class__.__name__,
                processing_time=processing_time,
                error=str(e)
            )

    def supports_file(self, file_path: str) -> bool:
        """
        Check if this processor supports the given file.

        Args:
            file_path: Path to the file

        Returns:
            True if file extension is supported
        """
        file_ext = Path(file_path).suffix
        return file_ext in self.supported_extensions

    def get_info(self) -> Dict[str, Any]:
        """
        Get information about this processor.

        Returns:
            Dictionary with processor information
        """
        return {
            "name": self.__class__.__name__,
            "supported_extensions": self.supported_extensions,
            "description": self.__class__.__doc__.strip() if self.__class__.__doc__ else ""
        }
