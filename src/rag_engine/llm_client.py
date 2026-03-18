"""
RAG Engine - LLM Client Module

This module provides a unified interface for LLM interactions supporting both
online (OpenAI, Anthropic) and offline (Ollama) models.

Core Dependencies:
- Uses MCP Server's core/config.py for configuration management
- Uses MCP Server's core/logger.py for centralized logging
"""

import os
import sys
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from enum import Enum

# Add parent directory to path to import MCP core modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from core.config import MCPConfig
from core.logger import MCPLogger

# Import LLM client libraries (conditional imports to handle missing dependencies)
try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from anthropic import AsyncAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


class LLMMode(str, Enum):
    """Enum for LLM operation modes."""
    ONLINE = "online"
    OFFLINE = "offline"
    HYBRID = "hybrid"


class LLMClient(ABC):
    """
    Abstract base class for LLM clients.

    All LLM clients (online and offline) must implement this interface
    to ensure consistent behavior across different providers.
    """

    def __init__(self, config: Optional[MCPConfig] = None, logger: Optional[MCPLogger] = None):
        """
        Initialize the LLM client.

        Args:
            config: MCP configuration instance
            logger: MCP logger instance
        """
        self.config = config or MCPConfig()
        self.logger = logger or MCPLogger()

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        context: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        Generate a response using the LLM.

        Args:
            prompt: User query/prompt
            context: Retrieved context from RAG
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional provider-specific parameters

        Returns:
            Generated response text

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError("Subclasses must implement generate method")

    @abstractmethod
    async def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in the text.

        Args:
            text: Input text

        Returns:
            Number of tokens

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        raise NotImplementedError("Subclasses must implement count_tokens method")

    def get_info(self) -> Dict[str, Any]:
        """
        Get information about the LLM client.

        Returns:
            Dictionary with client information
        """
        return {
            "type": self.__class__.__name__,
            "provider": getattr(self, "provider", "unknown")
        }


class OnlineLLMClient(LLMClient):
    """
    LLM client for online API-based models (OpenAI, Anthropic).

    Supports:
    - OpenAI: GPT-4, GPT-4-turbo, GPT-3.5-turbo
    - Anthropic: Claude-3 (Opus, Sonnet, Haiku)
    """

    def __init__(
        self,
        provider: str = "openai",
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the online LLM client.

        Args:
            provider: Provider name ("openai" or "anthropic")
            config: MCP configuration instance
            logger: MCP logger instance

        Raises:
            ValueError: If provider is not supported or API key is missing
        """
        super().__init__(config, logger)
        self.provider = provider.lower()

        self.logger.info(f"Initializing OnlineLLMClient with provider={self.provider}")

        # Initialize provider-specific client
        if self.provider == "openai":
            if not OPENAI_AVAILABLE:
                raise ImportError("OpenAI library not installed. Run: pip install openai")

            api_key = self.config.get("OPENAI_API_KEY")
            if not api_key or api_key == "your_openai_api_key_here":
                raise ValueError("OPENAI_API_KEY not configured")

            self.client = AsyncOpenAI(api_key=api_key)
            self.model = self.config.get("OPENAI_MODEL", default="gpt-4-turbo-preview")
            self.default_max_tokens = self.config.get_int("OPENAI_MAX_TOKENS", default=2000)
            self.default_temperature = self.config.get_float("OPENAI_TEMPERATURE", default=0.7)

        elif self.provider == "anthropic":
            if not ANTHROPIC_AVAILABLE:
                raise ImportError("Anthropic library not installed. Run: pip install anthropic")

            api_key = self.config.get("ANTHROPIC_API_KEY")
            if not api_key or api_key == "your_anthropic_api_key_here":
                raise ValueError("ANTHROPIC_API_KEY not configured")

            self.client = AsyncAnthropic(api_key=api_key)
            self.model = self.config.get("ANTHROPIC_MODEL", default="claude-3-sonnet-20240229")
            self.default_max_tokens = self.config.get_int("ANTHROPIC_MAX_TOKENS", default=2000)
            self.default_temperature = self.config.get_float("ANTHROPIC_TEMPERATURE", default=0.7)

        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        self.logger.info(f"Successfully initialized {self.provider} client with model={self.model}")

    async def generate(
        self,
        prompt: str,
        context: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        Generate a response using online LLM API.

        Args:
            prompt: User query
            context: Retrieved context
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters

        Returns:
            Generated response text

        Raises:
            Exception: If API call fails
        """
        max_tokens = max_tokens or self.default_max_tokens
        temperature = temperature or self.default_temperature

        # Construct system and user messages
        system_prompt = self._get_system_prompt()
        user_message = self._format_user_message(prompt, context)

        self.logger.info(f"Generating response with {self.provider}: prompt_length={len(prompt)}")

        try:
            if self.provider == "openai":
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs
                )
                answer = response.choices[0].message.content

            elif self.provider == "anthropic":
                response = await self.client.messages.create(
                    model=self.model,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_message}
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs
                )
                answer = response.content[0].text

            self.logger.info(f"Successfully generated response: length={len(answer)}")
            return answer

        except Exception as e:
            self.logger.error(f"Failed to generate response with {self.provider}: {str(e)}")
            raise

    async def count_tokens(self, text: str) -> int:
        """
        Estimate token count for the text.

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        # Simple estimation: ~4 characters per token
        # For production, use tiktoken for OpenAI or proper tokenizer for Anthropic
        return len(text) // 4

    def _get_system_prompt(self) -> str:
        """
        Get the strict system prompt for RAG queries.

        This prompt ensures the LLM ONLY uses provided context and does not
        rely on its pre-trained knowledge.
        """
        return """You are a knowledge extraction assistant. Your ONLY task is to extract and synthesize information from the provided document context below.

CRITICAL INSTRUCTIONS:
1. You MUST answer ONLY based on the information explicitly provided in the context
2. DO NOT use any external knowledge or information from your training
3. If the context does not contain the information needed to answer the question, you MUST respond: "I cannot answer this question based on the provided documents."
4. DO NOT make assumptions, inferences, or educated guesses beyond what is explicitly stated
5. When citing information, reference the specific document source
6. Be precise and only state facts that are directly present in the context

Remember: You are a document reader, not a general knowledge assistant. Stay strictly within the boundaries of the provided context."""

    def _format_user_message(self, prompt: str, context: str) -> str:
        """Format the user message with context and query."""
        return f"""DOCUMENT CONTEXT (This is your ONLY source of information):
---
{context}
---

USER QUESTION: {prompt}

INSTRUCTIONS:
- Answer the question using ONLY the information from the document context above
- If the answer is not in the context, say "I cannot answer this question based on the provided documents."
- Cite specific documents or sections when possible
- Be accurate and concise"""


class OfflineLLMClient(LLMClient):
    """
    LLM client for offline local models using Ollama.

    Supported models:
    - llama3:8b - General purpose (8B parameters)
    - llama3:70b - High quality (requires powerful GPU)
    - mistral:7b - Fast and efficient
    - phi3:medium - Compact, resource-friendly
    """

    def __init__(
        self,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the offline LLM client.

        Args:
            config: MCP configuration instance
            logger: MCP logger instance

        Raises:
            ImportError: If Ollama library not installed
            ValueError: If configuration is invalid
        """
        super().__init__(config, logger)

        if not OLLAMA_AVAILABLE:
            raise ImportError("Ollama library not installed. Run: pip install ollama")

        self.provider = "ollama"

        # Get configuration
        self.base_url = self.config.get("OLLAMA_BASE_URL", default="http://localhost:11434")
        self.model = self.config.get("OLLAMA_MODEL", default="llama3:latest")
        self.timeout = self.config.get_int("OLLAMA_TIMEOUT", default=120)
        self.num_ctx = self.config.get_int("OLLAMA_NUM_CTX", default=4096)
        self.default_temperature = self.config.get_float("OLLAMA_TEMPERATURE", default=0.7)

        self.logger.info(
            f"Initializing OfflineLLMClient: model={self.model}, url={self.base_url}"
        )

        # Initialize Ollama client
        try:
            self.client = ollama.AsyncClient(host=self.base_url)
            self.logger.info("Successfully initialized Ollama client")
        except Exception as e:
            self.logger.error(f"Failed to initialize Ollama client: {str(e)}")
            raise

    async def generate(
        self,
        prompt: str,
        context: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        Generate a response using local Ollama model.

        Args:
            prompt: User query
            context: Retrieved context
            max_tokens: Maximum tokens to generate (not directly supported by Ollama)
            temperature: Sampling temperature
            **kwargs: Additional Ollama parameters

        Returns:
            Generated response text

        Raises:
            Exception: If generation fails
        """
        temperature = temperature or self.default_temperature

        # Construct system and user messages
        system_prompt = self._get_system_prompt()
        user_message = self._format_user_message(prompt, context)

        self.logger.info(f"Generating response with Ollama: model={self.model}")

        try:
            response = await self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                options={
                    "temperature": temperature,
                    "num_ctx": self.num_ctx,
                    **(kwargs.get("options", {}))
                }
            )

            answer = response["message"]["content"]
            self.logger.info(f"Successfully generated response: length={len(answer)}")
            return answer

        except Exception as e:
            self.logger.error(f"Failed to generate response with Ollama: {str(e)}")
            raise

    async def count_tokens(self, text: str) -> int:
        """
        Estimate token count for the text.

        Args:
            text: Input text

        Returns:
            Estimated token count
        """
        # Simple estimation: ~4 characters per token
        return len(text) // 4

    def _get_system_prompt(self) -> str:
        """
        Get the strict system prompt for RAG queries.

        This prompt ensures the LLM ONLY uses provided context and does not
        rely on its pre-trained knowledge.
        """
        return """You are a knowledge extraction assistant. Your ONLY task is to extract and synthesize information from the provided document context below.

CRITICAL INSTRUCTIONS:
1. You MUST answer ONLY based on the information explicitly provided in the context
2. DO NOT use any external knowledge or information from your training
3. If the context does not contain the information needed to answer the question, you MUST respond: "I cannot answer this question based on the provided documents."
4. DO NOT make assumptions, inferences, or educated guesses beyond what is explicitly stated
5. When citing information, reference the specific document source
6. Be precise and only state facts that are directly present in the context

Remember: You are a document reader, not a general knowledge assistant. Stay strictly within the boundaries of the provided context."""

    def _format_user_message(self, prompt: str, context: str) -> str:
        """Format the user message with context and query."""
        return f"""DOCUMENT CONTEXT (This is your ONLY source of information):
---
{context}
---

USER QUESTION: {prompt}

INSTRUCTIONS:
- Answer the question using ONLY the information from the document context above
- If the answer is not in the context, say "I cannot answer this question based on the provided documents."
- Cite specific documents or sections when possible
- Be accurate and concise"""


class LLMClientFactory:
    """
    Factory class for creating LLM clients based on configuration.

    This factory handles the creation of online, offline, or hybrid LLM clients
    based on the LLM_MODE configuration setting.
    """

    @staticmethod
    def create(
        mode: Optional[str] = None,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ) -> LLMClient:
        """
        Create an LLM client based on the specified mode.

        Args:
            mode: LLM mode ("online", "offline", "hybrid")
            config: MCP configuration instance
            logger: MCP logger instance

        Returns:
            LLMClient instance (online or offline)

        Raises:
            ValueError: If mode is invalid or configuration is incomplete
        """
        config = config or MCPConfig()
        logger = logger or MCPLogger()

        # Get mode from parameter or config
        mode = mode or config.get("LLM_MODE", default="offline")
        mode = LLMMode(mode.lower())

        logger.info(f"Creating LLM client with mode={mode}")

        if mode == LLMMode.OFFLINE:
            return OfflineLLMClient(config=config, logger=logger)

        elif mode == LLMMode.ONLINE:
            # Determine provider (default to OpenAI)
            provider = "openai"
            # Could add logic to select provider based on additional config
            return OnlineLLMClient(provider=provider, config=config, logger=logger)

        elif mode == LLMMode.HYBRID:
            # For hybrid mode, return primary client
            # Fallback logic should be implemented in the calling code
            primary = config.get("LLM_PRIMARY", default="offline")
            if primary == "offline":
                return OfflineLLMClient(config=config, logger=logger)
            else:
                return OnlineLLMClient(provider="openai", config=config, logger=logger)

        else:
            raise ValueError(f"Invalid LLM mode: {mode}")


# Singleton instance for reuse
_llm_client_instance: Optional[LLMClient] = None


def get_llm_client(force_new: bool = False) -> LLMClient:
    """
    Get or create a singleton LLM client instance.

    Args:
        force_new: Force creation of new instance

    Returns:
        LLMClient instance
    """
    global _llm_client_instance

    if force_new or _llm_client_instance is None:
        _llm_client_instance = LLMClientFactory.create()

    return _llm_client_instance
