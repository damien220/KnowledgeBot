"""
Web API - Health Router

Provides health check endpoints for monitoring the API and MCP Server status.
This router only reports status - no data processing.
"""

import os
import sys
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from fastapi import APIRouter, Depends

from ..config import get_settings, WebAPISettings
from ..mcp_adapter import get_mcp_adapter, MCPAdapter
from ..models import HealthCheckResponse

router = APIRouter()

# Track startup time for uptime calculation
_startup_time: Optional[datetime] = None


def get_startup_time() -> datetime:
    """Get or initialize startup time."""
    global _startup_time
    if _startup_time is None:
        _startup_time = datetime.utcnow()
    return _startup_time


@router.get("/health", response_model=HealthCheckResponse)
async def health_check(
    include_details: bool = False,
    settings: WebAPISettings = Depends(get_settings),
    adapter: MCPAdapter = Depends(get_mcp_adapter)
) -> HealthCheckResponse:
    """
    Check API and service health.

    This endpoint only reports status - it does NOT process any data.

    Args:
        include_details: Include detailed service status

    Returns:
        Health status with optional service details
    """
    startup = get_startup_time()
    uptime = (datetime.utcnow() - startup).total_seconds()

    # Check MCP Server health
    mcp_healthy = await adapter.is_healthy()

    # Determine overall status
    if mcp_healthy:
        status = "healthy"
    else:
        status = "degraded"

    # Build response
    response = HealthCheckResponse(
        status=status,
        version=settings.app_version,
        timestamp=datetime.utcnow(),
        uptime_seconds=uptime
    )

    # Add service details if requested
    if include_details:
        response.services = {
            "api": "running",
            "mcp_server": "connected" if mcp_healthy else "disconnected"
        }

    return response
