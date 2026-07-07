"""FastAPI application for the KT & Debug Assistant.

Exposes /ingest, /chat, and /status endpoints and serves the static Chat UI.
"""

import os
import logging
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from dotenv import load_dotenv

# Load .env file if it exists (must be before any os.environ reads)
load_dotenv()

# Suppress HuggingFace unauthenticated warning
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", message=".*unauthenticated.*")
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from app.embeddings import EmbeddingService
from app.llm_client import AccentureGenAIClient, GeminiClient, GroqClient, OllamaClient
from app.models import (
    ChatRequest,
    ChatResponse,
    IngestionConfig,
    IngestionResult,
    SourceReference,
    StatusResponse,
)
from app.agent_engine import AgenticRAGEngine
from app.rag_engine import QueryMode, RAGEngine
from app.vector_store import VectorStore

# ---------------------------------------------------------------------------
# Module-level state – tracks ingestion progress
# ---------------------------------------------------------------------------

_ingestion_complete: bool = False
_last_ingestion: str | None = None

# ---------------------------------------------------------------------------
# Shared service instances (initialised in the lifespan handler)
# ---------------------------------------------------------------------------

_embedding_service: EmbeddingService | None = None
_vector_store: VectorStore | None = None
_llm_client: OllamaClient | GeminiClient | GroqClient | AccentureGenAIClient | None = None
_rag_engine: RAGEngine | None = None


def _get_embedding_service() -> EmbeddingService:
    """Lazy-initialise the embedding service (heavy model load)."""
    global _embedding_service
    if _embedding_service is None:
        model_name = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        _embedding_service = EmbeddingService(model_name=model_name)
    return _embedding_service


def _get_vector_store() -> VectorStore:
    """Return the shared VectorStore instance, creating it if needed."""
    global _vector_store
    if _vector_store is None:
        persist_dir = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_data")
        _vector_store = VectorStore(persist_dir=persist_dir)
    return _vector_store


def _get_llm_client() -> OllamaClient | GeminiClient | GroqClient | AccentureGenAIClient:
    """Return the shared LLM client. Priority: Accenture > Groq > Gemini > Ollama."""
    global _llm_client
    if _llm_client is None:
        acn_url = os.environ.get("ACCENTURE_LLM_URL", "")
        groq_key = os.environ.get("GROQ_API_KEY", "")
        gemini_key = os.environ.get("GEMINI_API_KEY", "")
        if acn_url:
            _llm_client = AccentureGenAIClient()
        elif groq_key:
            model = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
            _llm_client = GroqClient(api_key=groq_key, model=model)
        elif gemini_key:
            model = os.environ.get("LLM_MODEL", "gemini-2.0-flash")
            _llm_client = GeminiClient(api_key=gemini_key, model=model)
        else:
            base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
            model = os.environ.get("LLM_MODEL", "mistral")
            _llm_client = OllamaClient(base_url=base_url, model=model)
    return _llm_client


def _get_rag_engine() -> RAGEngine:
    """Return the shared RAGEngine instance, creating it if needed."""
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine(
            embedding_service=_get_embedding_service(),
            vector_store=_get_vector_store(),
            llm_client=_get_llm_client(),
        )
    return _rag_engine


# ---------------------------------------------------------------------------
# Lifespan – eagerly create lightweight services, defer heavy ones
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Startup / shutdown lifecycle hook."""
    # Eagerly initialise lightweight services
    global _ingestion_complete
    vs = _get_vector_store()
    _get_llm_client()
    # Auto-detect if data was previously ingested
    if vs.get_stats().get("count", 0) > 0:
        _ingestion_complete = True
    yield


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Application factory for the KT & Debug Assistant."""
    app = FastAPI(title="KT & Debug Assistant", lifespan=_lifespan)

    # ---- Task 10.1: POST /ingest ----------------------------------------

    @app.post("/ingest", response_model=IngestionResult)
    async def ingest(config: IngestionConfig) -> IngestionResult:
        """Validate IngestionConfig, run ingestion pipeline, return result."""
        global _ingestion_complete, _last_ingestion

        from app.ingestion import ingest_codebase  # noqa: WPS433

        embedding_svc = _get_embedding_service()
        vs = _get_vector_store()

        result = ingest_codebase(
            config=config,
            embedding_service=embedding_svc,
            vector_store=vs,
        )

        _ingestion_complete = True
        _last_ingestion = datetime.now(timezone.utc).isoformat()

        return result

    # ---- Task 10.2: POST /chat -------------------------------------------

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
        """Process a chat query through the RAG engine."""
        try:
            vs = _get_vector_store()
            stats = vs.get_stats()

            if stats.get("count", 0) == 0:
                raise HTTPException(
                    status_code=400,
                    detail="No codebase indexed. Run /ingest first.",
                )

            client = _get_llm_client()
            if not client.is_available():
                raise HTTPException(
                    status_code=503,
                    detail="LLM service unavailable. Ensure Ollama is running or GEMINI_API_KEY is set.",
                )

            engine = _get_rag_engine()
            is_agentic = request.mode.startswith("agent-")
            base_mode = request.mode.replace("agent-", "")
            mode = QueryMode(base_mode)

            if is_agentic:
                agent = AgenticRAGEngine(
                    embedding_service=_get_embedding_service(),
                    vector_store=vs,
                    llm_client=client,
                )
                result = agent.query(request.query, mode=mode, top_k=request.top_k)
            else:
                result = engine.query(request.query, mode=mode, top_k=request.top_k, history=request.history)

            sources = [
                SourceReference(
                    file_path=s.get("file_path", ""),
                    start_line=s.get("start_line"),
                    end_line=s.get("end_line"),
                    snippet=s.get("snippet", ""),
                )
                for s in result.sources
            ]

            return ChatResponse(
                answer=result.answer,
                sources=sources,
                mode=result.mode.value,
                chunks_used=len(sources),
            )
        except HTTPException:
            raise
        except Exception as e:
            logging.getLogger(__name__).exception("Chat endpoint error: %s", str(e))
            raise HTTPException(
                status_code=500,
                detail=f"Internal error: {type(e).__name__}: {str(e)}",
            )

    # ---- Task 10.3: GET /status ------------------------------------------

    @app.get("/status", response_model=StatusResponse)
    async def status() -> StatusResponse:
        """Return system health and readiness information."""
        client = _get_llm_client()
        vs = _get_vector_store()
        stats = vs.get_stats()

        return StatusResponse(
            ollama_available=client.is_available(),
            ollama_model=client.model,
            chromadb_chunks=stats.get("count", 0),
            ingestion_complete=_ingestion_complete,
            last_ingestion=_last_ingestion,
        )

    # ---- Task 10.4: Mount static files (MUST be last) --------------------

    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    if os.path.isdir(static_dir):
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

    return app


# ---------------------------------------------------------------------------
# Direct execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)
