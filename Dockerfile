# ============================================================================
# Knowledge Bot - Dockerfile
# ============================================================================
# Builds a single image used by both the API (uvicorn) and UI (streamlit)
# services defined in docker-compose.yml.
# ============================================================================

FROM python:3.11-slim

# --- Environment ---
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# --- System dependencies ---
# libmagic1    : required by python-magic (file type detection)
# libxml2      : required by lxml (HTML/XML processing)
# libxslt1.1   : required by lxml
# build-essential / gcc : required to compile some Python C-extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    libxml2 \
    libxslt1.1 \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# --- Working directory ---
WORKDIR /app

# --- Install MCP Server wheel (primary project dependency) ---
COPY mcp_server-1.0.0-py3-none-any.whl /tmp/mcp_server.whl
RUN pip install /tmp/mcp_server.whl && rm /tmp/mcp_server.whl

# --- Install Python dependencies ---
# Install CPU-only PyTorch first to keep the image size manageable
# (sentence-transformers pulls in torch; the GPU variant is ~3× larger)
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

# --- Copy application source ---
COPY . .

# --- Runtime data directories ---
RUN mkdir -p data/documents data/vector_db logs

# --- Ports ---
# 8000 : FastAPI / uvicorn (API service)
# 8501 : Streamlit (UI service)
EXPOSE 8000 8501

# Default command (overridden in docker-compose per service)
CMD ["uvicorn", "src.web_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
