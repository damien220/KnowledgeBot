"""
Document Processors - PDF Processor Module

This module provides PDF document processing capabilities using pypdf
with pdfplumber as a fallback for complex PDFs.

Core Dependencies:
- Uses MCP Server's core/config.py for configuration management
- Uses MCP Server's core/logger.py for centralized logging
"""

import os
import sys
from typing import Dict, Any, Optional
import asyncio

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from core.config import MCPConfig
from core.logger import MCPLogger
from .base_processor import BaseDocumentProcessor

# Import PDF libraries (conditional imports)
try:
    import pypdf
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False


class PDFProcessor(BaseDocumentProcessor):
    """
    PDF document processor using pypdf with pdfplumber fallback.

    This processor extracts text and metadata from PDF files.
    It first attempts extraction with pypdf, and falls back to
    pdfplumber if pypdf fails or returns insufficient text.

    Attributes:
        use_fallback: Whether to use pdfplumber fallback
        min_text_length: Minimum text length to consider extraction successful
    """

    def __init__(
        self,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the PDF processor.

        Args:
            config: MCP configuration instance
            logger: MCP logger instance

        Raises:
            ImportError: If neither pypdf nor pdfplumber is available
        """
        super().__init__(config, logger)

        if not PYPDF_AVAILABLE and not PDFPLUMBER_AVAILABLE:
            raise ImportError(
                "No PDF processing library available. "
                "Install with: pip install pypdf pdfplumber"
            )

        self.use_fallback = PDFPLUMBER_AVAILABLE
        self.min_text_length = 100  # Minimum characters to consider valid

        self.logger.info(
            f"PDF processor initialized: pypdf={PYPDF_AVAILABLE}, "
            f"pdfplumber={PDFPLUMBER_AVAILABLE}"
        )

    def _get_supported_extensions(self) -> list[str]:
        """Get supported file extensions for PDF."""
        return ['.pdf', '.PDF']

    async def extract_text(self, file_path: str) -> str:
        """
        Extract text from PDF file.

        Attempts extraction with pypdf first, falls back to pdfplumber
        if pypdf fails or returns insufficient text.

        Args:
            file_path: Path to the PDF file

        Returns:
            Extracted text content

        Raises:
            FileNotFoundError: If file does not exist
            ValueError: If PDF is encrypted or corrupted
            Exception: If both extraction methods fail
        """
        self.logger.info(f"Extracting text from PDF: {file_path}")

        text = ""

        # Try pypdf first
        if PYPDF_AVAILABLE:
            try:
                text = await self._extract_with_pypdf(file_path)
                if len(text.strip()) >= self.min_text_length:
                    self.logger.info(f"Successfully extracted text with pypdf: {len(text)} chars")
                    return text
                else:
                    self.logger.warning(
                        f"pypdf extracted insufficient text ({len(text)} chars), "
                        f"trying fallback..."
                    )
            except Exception as e:
                self.logger.warning(f"pypdf extraction failed: {str(e)}, trying fallback...")

        # Fallback to pdfplumber
        if self.use_fallback and PDFPLUMBER_AVAILABLE:
            try:
                text = await self._extract_with_pdfplumber(file_path)
                if len(text.strip()) >= self.min_text_length:
                    self.logger.info(
                        f"Successfully extracted text with pdfplumber: {len(text)} chars"
                    )
                    return text
            except Exception as e:
                self.logger.error(f"pdfplumber extraction failed: {str(e)}")
                raise

        # If we reach here, extraction failed
        if text:
            self.logger.warning(
                f"Extracted text is below minimum length ({len(text)} < {self.min_text_length})"
            )
            return text  # Return whatever we got
        else:
            raise ValueError("Failed to extract text from PDF with all available methods")

    async def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """
        Extract metadata from PDF file.

        Args:
            file_path: Path to the PDF file

        Returns:
            Dictionary with metadata (title, author, pages, etc.)

        Raises:
            FileNotFoundError: If file does not exist
            Exception: If metadata extraction fails
        """
        self.logger.info(f"Extracting metadata from PDF: {file_path}")

        metadata = {
            "filename": os.path.basename(file_path),
            "file_type": "pdf"
        }

        try:
            # Try to extract metadata with pypdf
            if PYPDF_AVAILABLE:
                loop = asyncio.get_event_loop()
                pdf_metadata = await loop.run_in_executor(
                    None,
                    self._extract_metadata_pypdf,
                    file_path
                )
                metadata.update(pdf_metadata)

            return metadata

        except Exception as e:
            self.logger.warning(f"Failed to extract PDF metadata: {str(e)}")
            # Return basic metadata even if extraction fails
            return metadata

    async def _extract_with_pypdf(self, file_path: str) -> str:
        """
        Extract text using pypdf library.

        Args:
            file_path: Path to PDF file

        Returns:
            Extracted text

        Raises:
            Exception: If extraction fails
        """
        loop = asyncio.get_event_loop()
        text = await loop.run_in_executor(
            None,
            self._pypdf_extract_sync,
            file_path
        )
        return text

    def _pypdf_extract_sync(self, file_path: str) -> str:
        """
        Synchronous pypdf text extraction (for thread pool).

        Args:
            file_path: Path to PDF file

        Returns:
            Extracted text
        """
        text_parts = []

        with open(file_path, 'rb') as file:
            reader = pypdf.PdfReader(file)

            # Check if encrypted
            if reader.is_encrypted:
                raise ValueError("PDF is encrypted and cannot be processed")

            # Extract text from all pages
            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    self.logger.warning(f"Failed to extract page {page_num}: {str(e)}")
                    continue

        return "\n\n".join(text_parts)

    async def _extract_with_pdfplumber(self, file_path: str) -> str:
        """
        Extract text using pdfplumber library.

        Args:
            file_path: Path to PDF file

        Returns:
            Extracted text

        Raises:
            Exception: If extraction fails
        """
        loop = asyncio.get_event_loop()
        text = await loop.run_in_executor(
            None,
            self._pdfplumber_extract_sync,
            file_path
        )
        return text

    def _pdfplumber_extract_sync(self, file_path: str) -> str:
        """
        Synchronous pdfplumber text extraction (for thread pool).

        Args:
            file_path: Path to PDF file

        Returns:
            Extracted text
        """
        text_parts = []

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    self.logger.warning(f"Failed to extract page {page_num}: {str(e)}")
                    continue

        return "\n\n".join(text_parts)

    def _extract_metadata_pypdf(self, file_path: str) -> Dict[str, Any]:
        """
        Extract metadata using pypdf (synchronous).

        Args:
            file_path: Path to PDF file

        Returns:
            Dictionary with metadata
        """
        metadata = {}

        try:
            with open(file_path, 'rb') as file:
                reader = pypdf.PdfReader(file)

                # Get page count
                metadata["page_count"] = len(reader.pages)

                # Get PDF metadata
                if reader.metadata:
                    if reader.metadata.title:
                        metadata["title"] = reader.metadata.title
                    if reader.metadata.author:
                        metadata["author"] = reader.metadata.author
                    if reader.metadata.subject:
                        metadata["subject"] = reader.metadata.subject
                    if reader.metadata.creator:
                        metadata["creator"] = reader.metadata.creator
                    if reader.metadata.producer:
                        metadata["producer"] = reader.metadata.producer
                    if reader.metadata.creation_date:
                        metadata["creation_date"] = str(reader.metadata.creation_date)
                    if reader.metadata.modification_date:
                        metadata["modification_date"] = str(reader.metadata.modification_date)

        except Exception as e:
            self.logger.warning(f"pypdf metadata extraction error: {str(e)}")

        return metadata


# Factory function to get PDF processor
def get_pdf_processor(
    config: Optional[MCPConfig] = None,
    logger: Optional[MCPLogger] = None
) -> PDFProcessor:
    """
    Get a PDF processor instance.

    Args:
        config: MCP configuration instance
        logger: MCP logger instance

    Returns:
        PDFProcessor instance
    """
    return PDFProcessor(config=config, logger=logger)
