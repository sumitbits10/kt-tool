"""Integration tests for the KT & Debug Assistant.

These tests exercise the full pipeline with real dependencies
(sentence-transformers, chromadb). They are marked with
@pytest.mark.integration and skipped when heavy deps are unavailable.
"""

import os
import sys
import types

# ---------------------------------------------------------------------------
# Stub the top-level "app" package so imports resolve from the source tree
# without requiring an install.  Only the package init is stubbed — the real
# sub-modules are loaded normally because integration tests need real code.
# ---------------------------------------------------------------------------
_app_dir = os.path.join(os.path.dirname(__file__), os.pardir, "app")
_app_dir = os.path.abspath(_app_dir)
_stub = types.ModuleType("app")
_stub.__path__ = [_app_dir]
_stub.__package__ = "app"
sys.modules["app"] = _stub

# ---------------------------------------------------------------------------
# Dependency gate — skip the entire module when heavy deps are missing.
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer  # noqa: F401
    import chromadb  # noqa: F401

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

import shutil
import tempfile
from unittest.mock import MagicMock, patch

import pytest

_skip = pytest.mark.skipif(
    not HAS_DEPS, reason="Requires sentence-transformers and chromadb"
)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

FIXTURE_FILES = {
    "UserService.java": (
        "package com.example.service;\n"
        "import java.util.List;\n"
        "public class UserService {\n"
        "    private final UserRepository repo;\n"
        "    public UserService(UserRepository repo) { this.repo = repo; }\n"
        "    public List<User> findAll() { return repo.findAll(); }\n"
        "    public void delete(long id) { repo.deleteById(id); }\n"
        "}\n"
    ),
    "OrderService.java": (
        "package com.example.service;\n"
        "public class OrderService {\n"
        "    public Order createOrder(String item, int qty) {\n"
        "        return new Order(item, qty);\n"
        "    }\n"
        "}\n"
    ),
    "app-config.xml": (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<beans>\n"
        '  <bean id="dataSource" class="org.apache.commons.dbcp2.BasicDataSource">\n'
        '    <property name="url" value="jdbc:mysql://localhost/mydb"/>\n'
        "  </bean>\n"
        "</beans>\n"
    ),
    "application.properties": (
        "app.name=IntegrationTest\n"
        "app.version=1.0\n"
        "db.host=localhost\n"
        "db.port=3306\n"
    ),
    "helpers.py": (
        '"""Helper utilities."""\n'
        "\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "def multiply(a, b):\n"
        "    return a * b\n"
    ),
    "README.md": (
        "# Test Project\n\n"
        "## Overview\n\n"
        "A sample project for integration testing.\n\n"
        "## Architecture\n\n"
        "Layered architecture with services and repositories.\n"
    ),
    "config.yaml": (
        "server:\n"
        "  host: localhost\n"
        "  port: 8080\n"
        "database:\n"
        "  name: testdb\n"
    ),
}


@pytest.fixture
def fixture_dir(tmp_path):
    """Create a temp directory populated with small fixture files."""
    src = tmp_path / "src"
    src.mkdir()
    for name, content in FIXTURE_FILES.items():
        (src / name).write_text(content, encoding="utf-8")
    return src


@pytest.fixture
def chroma_dir(tmp_path):
    """Provide a fresh temp directory for ChromaDB persistence."""
    d = tmp_path / "chroma"
    d.mkdir()
    return d


# =========================================================================
# Task 16.1 — Full ingestion pipeline
# =========================================================================


@_skip
@pytest.mark.integration
class TestFullIngestionPipeline:
    """Integration test: ingest fixture files with real EmbeddingService + VectorStore."""

    def test_ingest_fixtures(self, fixture_dir, chroma_dir):
        from app.embeddings import EmbeddingService
        from app.ingestion import ingest_codebase
        from app.models import IngestionConfig
        from app.vector_store import VectorStore

        embedding_svc = EmbeddingService()
        vs = VectorStore(persist_dir=str(chroma_dir))

        config = IngestionConfig(
            source_dir=str(fixture_dir),
            chunk_size=1500,
            chunk_overlap=200,
            clear_existing=False,
        )

        result = ingest_codebase(config, embedding_svc, vs)

        # All fixture files should be processed without errors
        assert result.files_processed > 0
        assert result.chunks_created > 0
        assert result.errors == []

        # VectorStore should reflect stored chunks
        stats = vs.get_stats()
        assert stats["count"] > 0
        assert stats["count"] == result.chunks_created


# =========================================================================
# Task 16.2 — Full RAG query pipeline
# =========================================================================


@_skip
@pytest.mark.integration
class TestFullRAGQueryPipeline:
    """Integration test: ingest → RAG query in KT mode → verify answer + sources.

    Only the OllamaClient is mocked (no local Ollama in CI).
    """

    def test_rag_kt_query(self, fixture_dir, chroma_dir):
        from app.embeddings import EmbeddingService
        from app.ingestion import ingest_codebase
        from app.models import IngestionConfig
        from app.rag_engine import QueryMode, RAGEngine
        from app.vector_store import VectorStore

        # --- Ingest fixtures with real embedding + vector store ---
        embedding_svc = EmbeddingService()
        vs = VectorStore(persist_dir=str(chroma_dir))

        config = IngestionConfig(
            source_dir=str(fixture_dir),
            chunk_size=1500,
            chunk_overlap=200,
            clear_existing=False,
        )
        ingest_codebase(config, embedding_svc, vs)

        # --- Mock only the LLM client ---
        mock_llm = MagicMock()
        mock_llm.generate.return_value = (
            "The UserService class manages user CRUD operations via a repository pattern."
        )

        # --- Build RAGEngine and query ---
        engine = RAGEngine(
            embedding_service=embedding_svc,
            vector_store=vs,
            llm_client=mock_llm,
        )

        result = engine.query(
            "How does the UserService work?", mode=QueryMode.KT, top_k=5
        )

        assert result.answer != ""
        assert len(result.sources) > 0
        assert result.mode == QueryMode.KT

        # The LLM should have been called exactly once
        mock_llm.generate.assert_called_once()


# =========================================================================
# Task 16.3 — /status endpoint
# =========================================================================


@_skip
@pytest.mark.integration
class TestStatusEndpoint:
    """/status endpoint returns expected fields reflecting system state."""

    def test_status_response_fields(self):
        from fastapi.testclient import TestClient

        from app.main import create_app

        app = create_app()
        client = TestClient(app)

        response = client.get("/status")
        assert response.status_code == 200

        data = response.json()
        assert "ollama_available" in data
        assert "ollama_model" in data
        assert "chromadb_chunks" in data
        assert "ingestion_complete" in data

        # Types
        assert isinstance(data["ollama_available"], bool)
        assert isinstance(data["ollama_model"], str)
        assert isinstance(data["chromadb_chunks"], int)
        assert isinstance(data["ingestion_complete"], bool)
