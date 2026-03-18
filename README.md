# Knowledge Lookup Bot

**Version**: 1.0.0 (Phase 1 - Foundation)
**Status**: Phase 1 Week 1 - Project Initialization Complete
**Base**: MCP Server v1.0.0

A RAG-powered team knowledge management system built on top of the MCP Server infrastructure. Upload documents, ask questions, and get intelligent answers with source citations.

---

## Features

### Phase 1 (Current)
- PDF document upload and indexing
- Intelligent Q&A with RAG (Retrieval-Augmented Generation)
- Vector-based semantic search using ChromaDB
- **Dual LLM Support**:
  - **Online mode**: OpenAI GPT-4, Anthropic Claude
  - **Offline mode**: Local Ollama models (llama3, mistral, phi3)
- Source citations with document references
- Simple Streamlit web interface
- RESTful API with FastAPI

### Upcoming Phases
- **Phase 2**: Multi-format support (DOCX, TXT, MD, HTML), Enhanced UI
- **Phase 3**: Smart memory, conversation context, hybrid search
- **Phase 4**: Production deployment, authentication, monitoring

---

## Quick Start

### Prerequisites

1. **Python 3.9+**
2. **MCP Server wheel** (in parent directory)
3. **Ollama** (optional, for offline LLM mode):
   ```bash
   # Install Ollama
   curl https://ollama.ai/install.sh | sh

   # Pull a model
   ollama pull llama3:8b
   ```
4. **OpenAI API Key** (optional, for online LLM mode)

### Installation

```bash
# Navigate to KnowledgeBot directory
cd KnowledgeBot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install MCP Server wheel (from parent directory)
pip install ../mcp_server-1.0.0-py3-none-any.whl

# Install KnowledgeBot dependencies
pip install -r requirements.txt

# Setup configuration
cp .env.example .env
# Edit .env with your settings (LLM mode, API keys, etc.)
```

### Configuration

Edit `.env` file to configure your setup:

#### For Offline Mode (Local Ollama):
```env
LLM_MODE=offline
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3:8b
```

#### For Online Mode (OpenAI):
```env
LLM_MODE=online
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4-turbo-preview
```

See `.env.example` for all configuration options.

### Running the Application

#### Terminal 1: Start FastAPI Backend
```bash
uvicorn src.web_api.main:app --reload --port 8000
```

#### Terminal 2: Start Streamlit UI
```bash
streamlit run ui/app.py --server.port 8501
```

#### Terminal 3 (if using Ollama):
```bash
ollama serve
```

Access the application at: `http://localhost:8501`

---

## Usage

### 1. Upload Documents

1. Open the web interface at `http://localhost:8501`
2. Navigate to "Upload Documents" page
3. Select a PDF file
4. Choose a theme/domain (optional)
5. Click "Upload"
6. Wait for processing (chunking, embedding, indexing)

### 2. Ask Questions

1. Navigate to "Query" page
2. Enter your question in natural language
3. Optionally select a theme to search within
4. Click "Search"
5. View the answer with source citations

### 3. Browse Documents

1. Navigate to "Document Library" page
2. View all uploaded documents
3. See document statistics
4. Delete documents if needed

---

## Architecture

### System Components

```
Streamlit UI
    ↓ HTTP
FastAPI Web Gateway
    ↓ JSON/MCP Protocol
MCP Server (subprocess)
    ↓ Tool Execution
Knowledge Tools (rag_query, document_upload, knowledge_index)
    ↓
RAG Engine (embeddings, vector search, LLM generation)
    ↓
ChromaDB (vectors) + Document Storage + LLM (online/offline)
```

### Key Technologies

- **Web Framework**: FastAPI (async, high-performance)
- **UI**: Streamlit (Phase 1), React (Phase 2+)
- **Vector Database**: ChromaDB (local, easy setup)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **LLM - Online**: OpenAI, Anthropic Claude
- **LLM - Offline**: Ollama (llama3, mistral, phi3)
- **Document Processing**: pypdf, pdfplumber
- **Base Infrastructure**: MCP Server v1.0.0

For detailed architecture, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Project Structure

```
KnowledgeBot/
├── README.md                    # This file
├── PLAN.md                      # Strategic development plan
├── requirements.txt             # Python dependencies
├── .env.example                 # Configuration template
│
├── src/                         # Source code
│   ├── web_api/                 # FastAPI application
│   │   ├── main.py              # API entry point
│   │   ├── mcp_adapter.py       # MCP Server interface
│   │   ├── routers/             # API endpoints
│   │   └── models/              # Request/response models
│   │
│   ├── knowledge_tools/         # Custom MCP tools
│   │   ├── rag_query_tool.py
│   │   ├── document_upload_tool.py
│   │   └── knowledge_index_tool.py
│   │
│   ├── rag_engine/              # RAG implementation
│   │   ├── embeddings.py        # Embedding generation
│   │   ├── vector_store.py      # ChromaDB interface
│   │   ├── retrieval.py         # Search & ranking
│   │   ├── chunking.py          # Document chunking
│   │   └── llm_client.py        # LLM abstraction
│   │
│   ├── document_processors/     # Document parsers
│   │   ├── base_processor.py
│   │   └── pdf_processor.py
│   │
│   └── utils/                   # Utilities
│
├── tests/                       # Tests
│   ├── unit/
│   └── integration/
│
├── docs/                        # Documentation
│   └── ARCHITECTURE.md
│
├── data/                        # Data storage
│   ├── documents/               # Uploaded documents
│   └── vector_db/               # ChromaDB persistence
│
└── logs/                        # Log files
```

---

## API Endpoints

### Document Management

- `POST /api/v1/documents/upload` - Upload a document
- `GET /api/v1/documents` - List all documents
- `DELETE /api/v1/documents/{document_id}` - Delete a document

### Knowledge Query

- `POST /api/v1/query` - Submit a knowledge query

### System

- `GET /api/v1/health` - Health check

API documentation available at: `http://localhost:8000/docs` (OpenAPI/Swagger)

---

## LLM Modes

### Online Mode

**Pros**:
- High-quality responses (GPT-4, Claude)
- No local compute requirements
- Large context windows
- Reliable

**Cons**:
- API costs per request
- Requires internet
- Data leaves local environment

**Setup**:
```env
LLM_MODE=online
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4-turbo-preview
```

### Offline Mode (Ollama)

**Pros**:
- No API costs
- Full data privacy
- No rate limits
- Works offline

**Cons**:
- Requires local compute (GPU recommended for large models)
- Lower quality than GPT-4/Claude
- Slower on CPU

**Setup**:
```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Pull a model (choose based on your hardware)
ollama pull llama3:8b      # 8B parameters, ~5GB RAM
ollama pull mistral:7b     # 7B parameters, faster
ollama pull phi3:medium    # Compact, 3.8B parameters

# Start Ollama
ollama serve
```

**Recommended Models**:
- **llama3:8b** - Best balance of quality and speed
- **mistral:7b** - Fast, efficient
- **phi3:medium** - Smallest, good for limited hardware

---

## Development

### Running Tests

```bash
# Unit tests
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v

# All tests with coverage
pytest tests/ --cov=src --cov-report=html
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint
ruff check src/ tests/

# Type check
mypy src/
```

---

## Troubleshooting

### Issue: "ChromaDB not found"
**Solution**: Ensure ChromaDB is installed: `pip install chromadb>=0.4.18`

### Issue: "Ollama connection refused"
**Solution**: Start Ollama server: `ollama serve`

### Issue: "OpenAI API error"
**Solution**: Check your API key in `.env` file: `OPENAI_API_KEY=sk-...`

### Issue: "MCP Server not starting"
**Solution**: Ensure MCP Server wheel is installed: `pip install ../mcp_server-1.0.0-py3-none-any.whl`

### Issue: "PDF processing failed"
**Solution**: Ensure PDF is not corrupted or password-protected. Try a different PDF.

---

## Configuration Reference

### Key Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_MODE` | LLM mode: online, offline, hybrid | offline |
| `OLLAMA_BASE_URL` | Ollama server URL | http://localhost:11434 |
| `OLLAMA_MODEL` | Ollama model name | llama3:8b |
| `OPENAI_API_KEY` | OpenAI API key | (required for online mode) |
| `OPENAI_MODEL` | OpenAI model | gpt-4-turbo-preview |
| `CHUNK_SIZE` | Tokens per chunk | 512 |
| `CHUNK_OVERLAP` | Overlap between chunks | 50 |
| `RAG_TOP_K` | Number of chunks to retrieve | 5 |
| `RAG_SIMILARITY_THRESHOLD` | Minimum similarity score | 0.6 |

See `.env.example` for complete list.

---

## Roadmap

### Phase 1: Foundation & Core RAG (Weeks 1-4) ✅ Week 1 Complete
- [x] Project structure setup
- [x] Requirements defined
- [x] Architecture designed
- [ ] Core module implementation (Week 1-2)
- [ ] Tool implementation (Week 2)
- [ ] API and UI development (Week 3-4)

### Phase 2: Multi-Format Support (Weeks 5-7)
- [ ] DOCX, TXT, MD, HTML processors
- [ ] React/Vue frontend
- [ ] Theme selector
- [ ] Enhanced RAG

### Phase 3: Smart Memory (Weeks 8-10)
- [ ] Context memory tool
- [ ] Hybrid search (vector + BM25)
- [ ] Query refinement
- [ ] Re-ranking

### Phase 4: Production Readiness (Weeks 11-13)
- [ ] Authentication & RBAC
- [ ] Monitoring dashboard
- [ ] Docker deployment
- [ ] Cloud-ready

---

## Contributing

Contributions welcome! Please:
1. Follow existing code style (black, ruff)
2. Add tests for new features
3. Update documentation
4. Follow the phased development plan

---

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) - System architecture and design
- [PLAN.md](PLAN.md) - Strategic development plan (13-week roadmap)
- [API Documentation](http://localhost:8000/docs) - OpenAPI/Swagger (when server running)

---

## License

MIT License (inherited from MCP Server)

---

## Support

For issues or questions:
1. Check [Troubleshooting](#troubleshooting) section
2. Review [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
3. Check MCP Server documentation in parent directory

---

**Current Status**: Phase 1, Week 1 Complete - Ready for module implementation

**Next Step**: Implement core RAG engine modules (embeddings, vector_store, llm_client)
