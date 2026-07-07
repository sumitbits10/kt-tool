"""Unit tests for input validation (Task 14.6).

Tests IngestionConfig and ChatRequest Pydantic validators.
"""

import os
import sys
import types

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

from pydantic import ValidationError  # noqa: E402

from app.models import ChatRequest, IngestionConfig  # noqa: E402


# ---------------------------------------------------------------------------
# IngestionConfig
# ---------------------------------------------------------------------------

class TestIngestionConfig:
    def test_valid_config_passes(self, tmp_path):
        cfg = IngestionConfig(source_dir=str(tmp_path))
        assert cfg.source_dir == str(tmp_path)
        assert cfg.chunk_size == 1500  # default

    def test_chunk_size_below_200_fails(self, tmp_path):
        with pytest.raises(ValidationError, match="chunk_size"):
            IngestionConfig(source_dir=str(tmp_path), chunk_size=100)

    def test_chunk_size_above_5000_fails(self, tmp_path):
        with pytest.raises(ValidationError, match="chunk_size"):
            IngestionConfig(source_dir=str(tmp_path), chunk_size=6000)

    def test_chunk_overlap_gte_chunk_size_fails(self, tmp_path):
        with pytest.raises(ValidationError, match="chunk_overlap"):
            IngestionConfig(source_dir=str(tmp_path), chunk_size=500, chunk_overlap=500)

    def test_non_existent_source_dir_fails(self):
        with pytest.raises(ValidationError, match="source_dir"):
            IngestionConfig(source_dir="/nonexistent/path/that/does/not/exist")


# ---------------------------------------------------------------------------
# ChatRequest
# ---------------------------------------------------------------------------

class TestChatRequest:
    def test_valid_request_passes(self):
        req = ChatRequest(query="How does auth work?")
        assert req.query == "How does auth work?"
        assert req.mode == "kt"
        assert req.top_k == 10

    def test_empty_query_fails(self):
        with pytest.raises(ValidationError, match="query"):
            ChatRequest(query="")

    def test_whitespace_only_query_fails(self):
        with pytest.raises(ValidationError, match="query"):
            ChatRequest(query="   ")

    def test_query_exceeding_10000_chars_fails(self):
        with pytest.raises(ValidationError, match="query"):
            ChatRequest(query="x" * 10001)

    def test_invalid_mode_fails(self):
        with pytest.raises(ValidationError, match="mode"):
            ChatRequest(query="test", mode="invalid")

    def test_top_k_below_1_fails(self):
        with pytest.raises(ValidationError, match="top_k"):
            ChatRequest(query="test", top_k=0)

    def test_top_k_above_30_fails(self):
        with pytest.raises(ValidationError, match="top_k"):
            ChatRequest(query="test", top_k=31)
