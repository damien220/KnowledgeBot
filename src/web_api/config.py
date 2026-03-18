"""
Web API - Configuration

This module provides configuration management for the FastAPI web application.
It loads settings from environment variables and .env files.
"""

import os
import sys
from typing import List, Optional
from functools import lru_cache

# Add parent paths for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from pydantic_settings import BaseSettings
from pydantic import Field


class WebAPISettings(BaseSettings):
    """
    Web API configuration settings.

    Loads from environment variables with KNOWLEDGEBOT_ prefix or .env file.
    """

    # Application Settings
    app_name: str = Field(default="KnowledgeLookupBot", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    app_env: str = Field(default="development", description="Environment: development, staging, production")
    debug: bool = Field(default=True, description="Debug mode")

    # API Server Settings
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_reload: bool = Field(default=True, description="Auto-reload on code changes")
    api_workers: int = Field(default=1, description="Number of worker processes")

    # CORS Settings
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8501"],
        description="Allowed CORS origins"
    )
    cors_credentials: bool = Field(default=True, description="Allow credentials")
    cors_methods: List[str] = Field(default=["*"], description="Allowed methods")
    cors_headers: List[str] = Field(default=["*"], description="Allowed headers")

    # MCP Server Settings
    mcp_server_mode: str = Field(default="subprocess", description="MCP Server mode")
    mcp_server_timeout: int = Field(default=30, description="MCP Server timeout in seconds")

    # File Upload Settings
    max_upload_size: int = Field(default=10485760, description="Max upload size in bytes (10MB)")
    allowed_extensions: List[str] = Field(
        default=["pdf", "docx", "txt", "md"],
        description="Allowed file extensions"
    )
    document_storage_path: str = Field(
        default="./data/documents",
        description="Path to store uploaded documents"
    )

    # Logging
    log_level: str = Field(default="INFO", description="Log level")

    class Config:
        env_prefix = ""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


@lru_cache()
def get_settings() -> WebAPISettings:
    """
    Get cached settings instance.

    Returns:
        WebAPISettings instance
    """
    return WebAPISettings()
