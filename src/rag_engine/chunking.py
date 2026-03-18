"""
RAG Engine - Chunking Module

This module provides document chunking strategies for splitting text into
semantically meaningful chunks for embedding and retrieval.

Strategy Documentation: See docs/ARCHITECTURE.md - Section "Chunking Strategies"
- Base Strategy: Fixed-size with overlap (implemented)
- Advanced Strategies: Semantic, recursive, document-aware (future)

Core Dependencies:
- Uses MCP Server's core/config.py for configuration management
- Uses MCP Server's core/logger.py for centralized logging
"""

import os
import sys
import re
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import uuid

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from core.config import MCPConfig
from core.logger import MCPLogger


@dataclass
class ChunkMetadata:
    """
    Metadata for a text chunk.

    Attributes:
        document_id: ID of the source document
        chunk_index: Position of chunk in document sequence
        filename: Original filename
        page_number: Page number (for PDF/DOCX)
        section_title: Section or heading title
        theme: Knowledge domain/theme
        timestamp: Creation timestamp
        custom: Additional custom metadata
    """
    document_id: str
    chunk_index: int
    filename: Optional[str] = None
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    theme: str = "general"
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    custom: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary."""
        data = {
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "theme": self.theme,
            "timestamp": self.timestamp
        }
        if self.filename:
            data["filename"] = self.filename
        if self.page_number is not None:
            data["page_number"] = self.page_number
        if self.section_title:
            data["section_title"] = self.section_title
        if self.custom:
            data.update(self.custom)
        return data


@dataclass
class TextChunk:
    """
    Represents a chunk of text with metadata.

    Attributes:
        id: Unique identifier
        text: Chunk text content
        metadata: Chunk metadata
    """
    id: str
    text: str
    metadata: ChunkMetadata

    @classmethod
    def create(cls, text: str, metadata: ChunkMetadata) -> "TextChunk":
        """
        Create a new chunk with auto-generated ID.

        Args:
            text: Chunk text
            metadata: Chunk metadata

        Returns:
            TextChunk instance
        """
        chunk_id = f"{metadata.document_id}_chunk_{metadata.chunk_index}_{uuid.uuid4().hex[:8]}"
        return cls(id=chunk_id, text=text, metadata=metadata)


class ChunkingStrategy(ABC):
    """
    Abstract base class for chunking strategies.

    All chunking strategies must implement the chunk_text method.
    See docs/ARCHITECTURE.md for available strategies.
    """

    def __init__(self, config: Optional[MCPConfig] = None, logger: Optional[MCPLogger] = None):
        """
        Initialize the chunking strategy.

        Args:
            config: MCP configuration instance
            logger: MCP logger instance
        """
        self.config = config or MCPConfig()
        self.logger = logger or MCPLogger()

    @abstractmethod
    def chunk_text(
        self,
        text: str,
        document_id: str,
        filename: Optional[str] = None,
        theme: Optional[str] = None,
        **kwargs
    ) -> List[TextChunk]:
        """
        Split text into chunks.

        Args:
            text: Input text to chunk
            document_id: Document identifier
            filename: Original filename
            theme: Knowledge domain
            **kwargs: Additional strategy-specific parameters

        Returns:
            List of TextChunk objects

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError("Subclasses must implement chunk_text method")

    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.

        Uses simple approximation: ~4 characters per token

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        return len(text) // 4


class FixedSizeChunkingStrategy(ChunkingStrategy):
    """
    Fixed-size chunking strategy with overlap.

    This is the base implementation that splits text into chunks of approximately
    fixed token size with overlap between consecutive chunks.

    Strategy: Base - Fixed-size with overlap
    See docs/ARCHITECTURE.md for other strategies like semantic or recursive chunking.

    Attributes:
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap between chunks in tokens
        min_chunk_size: Minimum chunk size in tokens
        respect_boundaries: Whether to respect sentence boundaries
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        min_chunk_size: Optional[int] = None,
        respect_boundaries: Optional[bool] = None,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the fixed-size chunking strategy.

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap size in tokens
            min_chunk_size: Minimum chunk size in tokens
            respect_boundaries: Whether to respect sentence boundaries
            config: MCP configuration instance
            logger: MCP logger instance
        """
        super().__init__(config, logger)

        # Get configuration
        self.chunk_size = chunk_size or self.config.get_int("CHUNK_SIZE", default=512)
        self.chunk_overlap = chunk_overlap or self.config.get_int("CHUNK_OVERLAP", default=50)
        self.min_chunk_size = min_chunk_size or self.config.get_int("MIN_CHUNK_SIZE", default=100)
        self.respect_boundaries = (
            respect_boundaries
            if respect_boundaries is not None
            else self.config.get_bool("RESPECT_BOUNDARIES", default=True)
        )

        self.logger.info(
            f"Initialized FixedSizeChunkingStrategy: "
            f"chunk_size={self.chunk_size}, overlap={self.chunk_overlap}, "
            f"respect_boundaries={self.respect_boundaries}"
        )

    def chunk_text(
        self,
        text: str,
        document_id: str,
        filename: Optional[str] = None,
        theme: Optional[str] = None,
        **kwargs
    ) -> List[TextChunk]:
        """
        Split text into fixed-size chunks with overlap.

        Args:
            text: Input text to chunk
            document_id: Document identifier
            filename: Original filename
            theme: Knowledge domain
            **kwargs: Additional parameters (page_number, section_title, etc.)

        Returns:
            List of TextChunk objects

        Raises:
            ValueError: If text is empty
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        theme = theme or self.config.get("DEFAULT_THEME", default="general")

        self.logger.info(
            f"Chunking text: length={len(text)}, document_id={document_id}"
        )

        # Split into sentences if respecting boundaries
        if self.respect_boundaries:
            sentences = self._split_into_sentences(text)
        else:
            # Character-based splitting
            sentences = [text]

        chunks = []
        chunk_index = 0
        current_chunk = []
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = self._estimate_tokens(sentence)

            # If single sentence exceeds chunk size, split it forcefully
            if sentence_tokens > self.chunk_size:
                # Save current chunk if exists
                if current_chunk:
                    chunk_text = " ".join(current_chunk).strip()
                    if self._estimate_tokens(chunk_text) >= self.min_chunk_size:
                        chunks.append(self._create_chunk(
                            chunk_text, chunk_index, document_id, filename, theme, **kwargs
                        ))
                        chunk_index += 1
                    current_chunk = []
                    current_tokens = 0

                # Split long sentence by characters
                sub_chunks = self._split_long_sentence(sentence)
                for sub_chunk in sub_chunks:
                    chunks.append(self._create_chunk(
                        sub_chunk, chunk_index, document_id, filename, theme, **kwargs
                    ))
                    chunk_index += 1
                continue

            # Check if adding sentence exceeds chunk size
            if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = " ".join(current_chunk).strip()
                if self._estimate_tokens(chunk_text) >= self.min_chunk_size:
                    chunks.append(self._create_chunk(
                        chunk_text, chunk_index, document_id, filename, theme, **kwargs
                    ))
                    chunk_index += 1

                # Start new chunk with overlap
                overlap_sentences = self._get_overlap_sentences(
                    current_chunk, self.chunk_overlap
                )
                current_chunk = overlap_sentences
                current_tokens = sum(self._estimate_tokens(s) for s in current_chunk)

            # Add sentence to current chunk
            current_chunk.append(sentence)
            current_tokens += sentence_tokens

        # Add final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk).strip()
            if self._estimate_tokens(chunk_text) >= self.min_chunk_size:
                chunks.append(self._create_chunk(
                    chunk_text, chunk_index, document_id, filename, theme, **kwargs
                ))

        self.logger.info(f"Created {len(chunks)} chunks from text")
        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.

        Uses basic regex-based sentence splitting.

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        # Basic sentence splitting on .!?
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _split_long_sentence(self, sentence: str) -> List[str]:
        """
        Split a long sentence that exceeds chunk size.

        Args:
            sentence: Long sentence to split

        Returns:
            List of sub-chunks
        """
        # Character-based splitting with chunk_size * 4 (approx chars per token)
        char_size = self.chunk_size * 4
        chunks = []
        for i in range(0, len(sentence), char_size):
            chunk = sentence[i:i + char_size]
            if chunk.strip():
                chunks.append(chunk.strip())
        return chunks

    def _get_overlap_sentences(self, sentences: List[str], overlap_tokens: int) -> List[str]:
        """
        Get sentences from end of list that fit within overlap size.

        Args:
            sentences: List of sentences
            overlap_tokens: Target overlap size in tokens

        Returns:
            List of overlap sentences
        """
        overlap = []
        tokens = 0
        for sentence in reversed(sentences):
            sentence_tokens = self._estimate_tokens(sentence)
            if tokens + sentence_tokens > overlap_tokens:
                break
            overlap.insert(0, sentence)
            tokens += sentence_tokens
        return overlap

    def _create_chunk(
        self,
        text: str,
        chunk_index: int,
        document_id: str,
        filename: Optional[str],
        theme: str,
        **kwargs
    ) -> TextChunk:
        """
        Create a TextChunk with metadata.

        Args:
            text: Chunk text
            chunk_index: Chunk position
            document_id: Document ID
            filename: Filename
            theme: Knowledge domain
            **kwargs: Additional metadata

        Returns:
            TextChunk instance
        """
        metadata = ChunkMetadata(
            document_id=document_id,
            chunk_index=chunk_index,
            filename=filename,
            theme=theme,
            page_number=kwargs.get("page_number"),
            section_title=kwargs.get("section_title"),
            custom=kwargs.get("custom", {})
        )
        return TextChunk.create(text=text, metadata=metadata)


# Future chunking strategies can be implemented here:
# - SemanticChunkingStrategy: Use NLP to chunk by semantic meaning
# - RecursiveChunkingStrategy: Hierarchical chunking with multiple levels
# - DocumentAwareChunkingStrategy: Respect document structure (headings, paragraphs)


def get_chunking_strategy(
    strategy: str = "fixed",
    config: Optional[MCPConfig] = None,
    logger: Optional[MCPLogger] = None,
    **kwargs
) -> ChunkingStrategy:
    """
    Factory function to get a chunking strategy.

    Args:
        strategy: Strategy name ("fixed", "semantic", "recursive", etc.)
        config: MCP configuration instance
        logger: MCP logger instance
        **kwargs: Strategy-specific parameters

    Returns:
        ChunkingStrategy instance

    Raises:
        ValueError: If strategy is not supported
    """
    config = config or MCPConfig()
    logger = logger or MCPLogger()

    if strategy == "fixed":
        return FixedSizeChunkingStrategy(config=config, logger=logger, **kwargs)
    # Future strategies:
    # elif strategy == "semantic":
    #     return SemanticChunkingStrategy(config=config, logger=logger, **kwargs)
    # elif strategy == "recursive":
    #     return RecursiveChunkingStrategy(config=config, logger=logger, **kwargs)
    else:
        raise ValueError(f"Unsupported chunking strategy: {strategy}")
