"""
Web API - MCP Adapter

This module provides the communication bridge between the FastAPI web application
and the MCP Server. It handles subprocess management and protocol translation.

Architecture:
- The Web API (main.py) receives HTTP requests from clients/UI
- Routers validate requests using Pydantic models
- This adapter translates requests to MCP protocol format
- MCP Server processes requests and returns responses
- The adapter translates responses back to the web layer

The UI/Web layer NEVER processes data - it only sends to MCP Server and displays results.
"""

import os
import sys
import json
import asyncio
import subprocess
import uuid
from typing import Optional, Dict, Any
from datetime import datetime

# Add parent paths for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../Initial_core")))

from core.config import MCPConfig
from core.logger import MCPLogger


class MCPAdapterError(Exception):
    """Custom exception for MCP Adapter errors."""
    pass


class MCPAdapter:
    """
    Adapter for communicating with the MCP Server via subprocess.

    This adapter:
    1. Manages MCP Server subprocess lifecycle
    2. Translates web requests to MCP RequestMessage format
    3. Sends requests via stdin and reads responses from stdout
    4. Handles timeouts and error recovery

    The web layer uses this adapter exclusively - no direct data processing.
    """

    def __init__(
        self,
        config: Optional[MCPConfig] = None,
        logger: Optional[MCPLogger] = None
    ):
        """
        Initialize the MCP Adapter.

        Args:
            config: MCP configuration instance
            logger: MCP logger instance
        """
        self.config = config or MCPConfig()
        self.logger = logger or MCPLogger()

        # Configuration
        self.timeout = self.config.get_int("MCP_SERVER_TIMEOUT", default=30)
        self.server_mode = self.config.get("MCP_SERVER_MODE", default="subprocess")

        # Subprocess management
        self.process: Optional[subprocess.Popen] = None
        self._lock = asyncio.Lock()

        self.logger.info(f"MCPAdapter initialized: mode={self.server_mode}, timeout={self.timeout}s")

    async def start(self):
        """
        Start the MCP Server subprocess.

        Raises:
            MCPAdapterError: If server fails to start
        """
        if self.process is not None and self.process.poll() is None:
            self.logger.info("MCP Server already running")
            return

        self.logger.info("Starting MCP Server subprocess...")

        try:
            # Start MCP Server
            self.process = subprocess.Popen(
                ["mcp-server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1
            )

            self.logger.info(f"MCP Server started with PID: {self.process.pid}")

        except FileNotFoundError:
            self.logger.error("mcp-server command not found. Is MCP Server installed?")
            raise MCPAdapterError("MCP Server not installed. Run: pip install ../mcp_server-1.0.0-py3-none-any.whl")
        except Exception as e:
            self.logger.error(f"Failed to start MCP Server: {str(e)}")
            raise MCPAdapterError(f"Failed to start MCP Server: {str(e)}")

    async def stop(self):
        """Stop the MCP Server subprocess."""
        if self.process is not None:
            self.logger.info("Stopping MCP Server...")
            try:
                # Send shutdown command
                await self._send_control_message({"type": "shutdown"})
                self.process.wait(timeout=5)
            except Exception:
                self.process.terminate()
                self.process.wait(timeout=5)
            finally:
                self.process = None
                self.logger.info("MCP Server stopped")

    async def is_healthy(self) -> bool:
        """
        Check if MCP Server is healthy.

        Returns:
            True if server responds to ping
        """
        try:
            response = await self._send_control_message({"type": "ping"})
            return response.get("type") == "pong"
        except Exception:
            return False

    async def send_query(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        theme: Optional[str] = None,
        max_chunks: int = 5,
        include_citations: bool = True
    ) -> Dict[str, Any]:
        """
        Send a RAG query to the MCP Server.

        The web layer calls this method - it does NOT process the query itself.
        All processing happens in the MCP Server.

        Args:
            query: User's question
            session_id: Session identifier
            user_id: User identifier
            theme: Knowledge domain filter
            max_chunks: Maximum chunks to retrieve
            include_citations: Whether to include citations

        Returns:
            Response dictionary from MCP Server
        """
        request = self._build_request(
            session_id=session_id,
            user_id=user_id,
            query=query,
            tool="rag_query",
            tool_args={
                "query": query,
                "theme": theme,
                "max_chunks": max_chunks,
                "include_citations": include_citations
            }
        )

        return await self._send_request(request)

    async def upload_document(
        self,
        file_path: str,
        filename: Optional[str] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        theme: str = "general",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Send a document upload request to the MCP Server.

        The web layer saves the file and passes the path - MCP Server processes it.

        Args:
            file_path: Path to the saved document file
            filename: Original filename
            session_id: Session identifier
            user_id: User identifier
            theme: Knowledge domain
            metadata: Additional metadata

        Returns:
            Response dictionary from MCP Server
        """
        request = self._build_request(
            session_id=session_id,
            user_id=user_id,
            query="upload document",
            tool="document_upload",
            tool_args={
                "file_path": file_path,
                "filename": filename or os.path.basename(file_path),
                "theme": theme,
                "metadata": metadata or {}
            }
        )

        return await self._send_request(request)

    async def manage_index(
        self,
        action: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        document_id: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 100,
        offset: int = 0
    ) -> Dict[str, Any]:
        """
        Send an index management request to the MCP Server.

        Args:
            action: Action to perform (list, stats, search, delete)
            session_id: Session identifier
            user_id: User identifier
            document_id: Document ID (for delete)
            filters: Metadata filters (for search)
            limit: Max results (for list)
            offset: Pagination offset

        Returns:
            Response dictionary from MCP Server
        """
        request = self._build_request(
            session_id=session_id,
            user_id=user_id,
            query=f"index {action}",
            tool="knowledge_index",
            tool_args={
                "action": action,
                "document_id": document_id,
                "filters": filters,
                "limit": limit,
                "offset": offset
            }
        )

        return await self._send_request(request)

    def _build_request(
        self,
        session_id: Optional[str],
        user_id: Optional[str],
        query: str,
        tool: str,
        tool_args: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Build an MCP RequestMessage.

        Args:
            session_id: Session identifier
            user_id: User identifier
            query: Query string
            tool: Tool name to execute
            tool_args: Tool arguments

        Returns:
            MCP RequestMessage dictionary
        """
        return {
            "session_id": session_id or f"session_{uuid.uuid4().hex[:8]}",
            "user_id": user_id or "anonymous",
            "query": query,
            "metadata": {
                "tool": tool,
                "tool_args": tool_args,
                "timestamp": datetime.utcnow().isoformat()
            }
        }

    async def _send_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Send a request to the MCP Server and get response.

        Args:
            request: MCP RequestMessage

        Returns:
            MCP ResponseMessage

        Raises:
            MCPAdapterError: If communication fails
        """
        async with self._lock:
            # Ensure server is running
            if self.process is None or self.process.poll() is not None:
                await self.start()

            self.logger.info(f"Sending request to MCP Server: tool={request['metadata'].get('tool')}")

            try:
                # Send request
                request_json = json.dumps(request) + "\n"
                self.process.stdin.write(request_json)
                self.process.stdin.flush()

                # Read response with timeout
                loop = asyncio.get_event_loop()
                response_line = await asyncio.wait_for(
                    loop.run_in_executor(None, self.process.stdout.readline),
                    timeout=self.timeout
                )

                if not response_line:
                    raise MCPAdapterError("Empty response from MCP Server")

                response = json.loads(response_line)
                self.logger.info("Received response from MCP Server")

                return response

            except asyncio.TimeoutError:
                self.logger.error(f"MCP Server timeout after {self.timeout}s")
                raise MCPAdapterError(f"MCP Server timeout after {self.timeout}s")
            except json.JSONDecodeError as e:
                self.logger.error(f"Invalid JSON response: {str(e)}")
                raise MCPAdapterError(f"Invalid response from MCP Server: {str(e)}")
            except Exception as e:
                self.logger.error(f"MCP communication error: {str(e)}")
                raise MCPAdapterError(f"MCP communication error: {str(e)}")

    async def _send_control_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Send a control message (ping, status, shutdown) to the MCP Server."""
        if self.process is None or self.process.poll() is not None:
            raise MCPAdapterError("MCP Server not running")

        try:
            message_json = json.dumps(message) + "\n"
            self.process.stdin.write(message_json)
            self.process.stdin.flush()

            loop = asyncio.get_event_loop()
            response_line = await asyncio.wait_for(
                loop.run_in_executor(None, self.process.stdout.readline),
                timeout=5
            )

            return json.loads(response_line) if response_line else {}

        except Exception as e:
            self.logger.error(f"Control message error: {str(e)}")
            raise MCPAdapterError(f"Control message failed: {str(e)}")


# Singleton instance
_mcp_adapter_instance: Optional[MCPAdapter] = None


def get_mcp_adapter() -> MCPAdapter:
    """
    Get or create a singleton MCP Adapter instance.

    Returns:
        MCPAdapter instance
    """
    global _mcp_adapter_instance

    if _mcp_adapter_instance is None:
        _mcp_adapter_instance = MCPAdapter()

    return _mcp_adapter_instance
