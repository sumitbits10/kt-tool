"""Unit tests for prompt building (Task 14.5).

Tests mode-specific templates, context inclusion, and truncation.
Uses unittest.mock to avoid loading heavy dependencies (EmbeddingService,
VectorStore, OllamaClient).
"""

import os
import sys
import types
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Bootstrap: lightweight ``app`` package stub
# ---------------------------------------------------------------------------
_app_dir = os.path.join(os.path.dirname(__file__), os.pardir, "app")
_app_dir = os.path.abspath(_app_dir)

_stub = types.ModuleType("app")
_stub.__path__ = [_app_dir]
_stub.__package__ = "app"
sys.modules["app"] = _stub

# Stub out heavy sub-modules so their top-level imports don't fail
for mod_name in ("app.embeddings", "app.vector_store", "app.llm_client"):
    sys.modules[mod_name] = types.ModuleType(mod_name)

# Provide the classes that rag_engine imports from those modules
sys.modules["app.embeddings"].EmbeddingService = MagicMock  # type: ignore[attr-defined]
sys.modules["app.vector_store"].VectorStore = MagicMock  # type: ignore[attr-defined]
sys.modules["app.llm_client"].OllamaClient = MagicMock  # type: ignore[attr-defined]

from app.rag_engine import (  # noqa: E402
    KT_SYSTEM_PROMPT,
    DEBUG_SYSTEM_PROMPT,
    QueryMode,
    RAGEngine,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine(max_tokens: int = 4096) -> RAGEngine:
    """Create a RAGEngine with mocked dependencies."""
    return RAGEngine(
        embedding_service=MagicMock(),
        vector_store=MagicMock(),
        llm_client=MagicMock(),
        max_tokens=max_tokens,
    )


def _make_chunks(n: int = 3) -> list[dict]:
    """Create *n* fake retrieved chunks."""
    return [
        {
            "content": f"Content of chunk {i} with some code details.",
            "metadata": {
                "file_path": f"src/module_{i}.java",
                "file_type": "java",
                "start_line": i * 10 + 1,
                "end_line": i * 10 + 20,
            },
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# KT mode prompt
# ---------------------------------------------------------------------------

class TestKTModePrompt:
    def test_kt_system_prompt_contains_architecture_terms(self):
        for term in ("architecture", "design", "flows"):
            assert term in KT_SYSTEM_PROMPT.lower()

    def test_kt_prompt_contains_query(self):
        engine = _make_engine()
        prompt = engine._build_prompt("How does auth work?", _make_chunks(), QueryMode.KT)
        assert "How does auth work?" in prompt


# ---------------------------------------------------------------------------
# Debug mode prompt
# ---------------------------------------------------------------------------

class TestDebugModePrompt:
    def test_debug_system_prompt_contains_analysis_terms(self):
        for term in ("root cause", "stack trace", "analysis"):
            assert term.lower() in DEBUG_SYSTEM_PROMPT.lower()

    def test_debug_prompt_contains_query(self):
        engine = _make_engine()
        prompt = engine._build_prompt("NullPointerException at line 42", _make_chunks(), QueryMode.DEBUG)
        assert "NullPointerException" in prompt


# ---------------------------------------------------------------------------
# Context blocks labelled with file paths
# ---------------------------------------------------------------------------

class TestContextBlocks:
    def test_context_blocks_labelled_with_file_paths(self):
        engine = _make_engine()
        chunks = _make_chunks(2)
        prompt = engine._build_prompt("query", chunks, QueryMode.KT)
        assert "src/module_0.java" in prompt
        assert "src/module_1.java" in prompt

    def test_context_blocks_contain_content(self):
        engine = _make_engine()
        chunks = _make_chunks(1)
        prompt = engine._build_prompt("query", chunks, QueryMode.KT)
        assert "Content of chunk 0" in prompt


# ---------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------

class TestTruncation:
    def test_truncation_removes_least_relevant_chunks(self):
        # Use a very small token limit so truncation kicks in
        engine = _make_engine(max_tokens=50)
        chunks = _make_chunks(5)
        prompt = engine._build_prompt("query", chunks, QueryMode.KT)
        # The prompt should still contain the query
        assert "query" in prompt
        # Estimated tokens = len(prompt)/4 should be <= max_tokens
        assert len(prompt) / 4 <= 50

    def test_empty_chunks_returns_just_query(self):
        engine = _make_engine()
        prompt = engine._build_prompt("What is this?", [], QueryMode.KT)
        assert "What is this?" in prompt
        # No source labels should appear
        assert "Source:" not in prompt
