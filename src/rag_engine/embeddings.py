"""
RAG Engine - Embeddings Module

This module provides embedding generation services using sentence-transformers.
It supports batch processing and caching for efficient embedding generation.

Core Dependencies:
- Uses MCP Server's core/config.py for configuration management
- Uses MCP Server's core/logger.py for centralized logging
"""

import os
import sys
from typing import List, Optional, Dict, Any
import asyncio
from functools import lru_cache

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from sentence_transformers import SentenceTransformer
import numpy as np
from core.config import MCPConfig
from core.logger import MCPLogger


class EmbeddingService:
    """
    Service for generating text embeddings using sentence-transformers.

    This is the base implementation for embedding generation. The service uses
    a pre-trained sentence-transformer model to generate dense vector embeddings
    for text chunks and queries.

    Attributes:
        model_name: Name of the sentence-transformers model
        device: Device to run the model on (cpu, cuda, mps)
        model: Loaded SentenceTransformer model
        embedding_dim: Dimension of the generated embeddings
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the EmbeddingService.

        Args:
            model_name: Sentence-transformers model name (overrides config)
            device: Device to use (cpu, cuda, mps) (overrides config)
            config: MCP configuration instance
            logger: MCP logger instance
        """
        # Initialize MCP core modules
        self.config = config or MCPConfig()
        self.logger = logger or MCPLogger()

        # Get configuration
        self.model_name = model_name or self.config.get(
            "EMBEDDING_MODEL",
            default="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.device = device or self.config.get("EMBEDDING_DEVICE", default="cpu")
        self.batch_size = self.config.get_int("EMBEDDING_BATCH_SIZE", default=32)

        self.logger.info(
            f"Initializing EmbeddingService with model={self.model_name}, device={self.device}"
        )

        # Load model
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            self.logger.info(
                f"Successfully loaded embedding model. Dimension: {self.embedding_dim}"
            )
        except Exception as e:
            self.logger.error(f"Failed to load embedding model: {str(e)}")
            raise

    async def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            List of floats representing the embedding vector

        Raises:
            ValueError: If text is empty
            Exception: If embedding generation fails
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            # Run in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                None,
                lambda: self.model.encode(text, convert_to_numpy=True)
            )

            return embedding.tolist()

        except Exception as e:
            self.logger.error(f"Failed to generate embedding: {str(e)}")
            raise

    async def embed_batch(
        self,
        texts: List[str],
        show_progress: bool = False
    ) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        This method is more efficient than calling embed_text multiple times
        as it processes texts in batches.

        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress bar

        Returns:
            List of embedding vectors (each vector is a list of floats)

        Raises:
            ValueError: If texts list is empty
            Exception: If embedding generation fails
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")

        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("No valid texts to embed")

        self.logger.info(f"Generating embeddings for {len(valid_texts)} texts")

        try:
            # Run in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None,
                lambda: self.model.encode(
                    valid_texts,
                    batch_size=self.batch_size,
                    show_progress_bar=show_progress,
                    convert_to_numpy=True
                )
            )

            result = embeddings.tolist()
            self.logger.info(f"Successfully generated {len(result)} embeddings")
            return result

        except Exception as e:
            self.logger.error(f"Failed to generate batch embeddings: {str(e)}")
            raise

    def get_embedding_dim(self) -> int:
        """
        Get the dimension of embeddings produced by this service.

        Returns:
            Integer representing embedding dimension
        """
        return self.embedding_dim

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "embedding_dim": self.embedding_dim,
            "batch_size": self.batch_size,
            "max_seq_length": getattr(self.model, "max_seq_length", None)
        }


# Singleton instance for reuse across the application
_embedding_service_instance: Optional[EmbeddingService] = None


def get_embedding_service(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    force_new: bool = False
) -> EmbeddingService:
    """
    Get or create a singleton EmbeddingService instance.

    This function ensures that only one embedding model is loaded in memory,
    improving efficiency and reducing resource usage.

    Args:
        model_name: Model name (creates new instance if different from current)
        device: Device to use (creates new instance if different from current)
        force_new: Force creation of new instance

    Returns:
        EmbeddingService instance
    """
    global _embedding_service_instance

    if force_new or _embedding_service_instance is None:
        _embedding_service_instance = EmbeddingService(
            model_name=model_name,
            device=device
        )
    elif model_name and model_name != _embedding_service_instance.model_name:
        _embedding_service_instance = EmbeddingService(
            model_name=model_name,
            device=device
        )

    return _embedding_service_instance
