"""Property-based tests for the KT & Debug Assistant (Tasks 15.1–15.8).

Uses Hypothesis to verify correctness properties across randomised inputs.
"""

import os
import sys
import types
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

# ---------------------------------------------------------------------------
# Bootstrap: lightweight ``app`` package stub so we can import app.models,
# app.chunker, app.stack_trace, and app.rag_engine without pulling in heavy
# dependencies (sentence-transformers, chromadb, etc.).
# ---------------------------------------------------------------------------
_app_dir = os.path.join(os.path.dirname(__file__), os.pardir, "app")
_app_dir = os.path.abspath(_app_dir)

_stub = types.ModuleType("app")
_stub.__path__ = [_app_dir]
_stub.__package__ = "app"
sys.modules["app"] = _stub

# Stub heavy modules
for mod_name in ("app.embeddings", "app.vector_store", "app.llm_client"):
    sys.modules[mod_name] = types.ModuleType(mod_name)

sys.modules["app.embeddings"].EmbeddingService = MagicMock
sys.modules["app.vector_store"].VectorStore = MagicMock
sys.modules["app.llm_client"].OllamaClient = MagicMock

from pydantic import ValidationError  # noqa: E402

from app.models import (  # noqa: E402
    ChatRequest,
    Chunk,
    FileType,
    IngestionConfig,
    ParsedDocument,
)
from app.chunker import (  # noqa: E402
    CodeAwareChunker,
    ConfigChunker,
    DocumentChunker,
)
from app.stack_trace import extract_stack_references  # noqa: E402
from app.rag_engine import (  # noqa: E402
    KT_SYSTEM_PROMPT,
    DEBUG_SYSTEM_PROMPT,
    QueryMode,
    RAGEngine,
)


# ===========================================================================
# 15.1 — Property 4: Chunk Size Bound
# ===========================================================================
# For any text content and max_chunk_size, all chunks produced by
# CodeAwareChunker, ConfigChunker, and DocumentChunker have
# content length <= max_chunk_size.
#
# **Validates: Requirements 2.5**
# ===========================================================================

_CHUNK_FILE_TYPES = {
    FileType.JAVA: CodeAwareChunker,
    FileType.XML: ConfigChunker,
    FileType.MARKDOWN: DocumentChunker,
}


@given(
    content=st.text(min_size=1, max_size=5000),
    max_chunk_size=st.integers(min_value=200, max_value=5000),
)
@settings(max_examples=50)
def test_chunk_size_bound(content: str, max_chunk_size: int):
    """Property 4 — every chunk's content length ≤ max_chunk_size."""
    for file_type, chunker_cls in _CHUNK_FILE_TYPES.items():
        doc = ParsedDocument(
            file_path="test_file",
            file_type=file_type,
            content=content,
        )
        if chunker_cls is CodeAwareChunker:
            chunker = chunker_cls(max_chunk_size=max_chunk_size, overlap=min(50, max_chunk_size - 1))
        elif chunker_cls is ConfigChunker:
            chunker = chunker_cls(max_chunk_size=max_chunk_size)
        else:
            chunker = chunker_cls(max_chunk_size=max_chunk_size, overlap=min(50, max_chunk_size - 1))

        chunks = chunker.chunk(doc)
        for chunk in chunks:
            assert len(chunk.content) <= max_chunk_size, (
                f"{chunker_cls.__name__}: chunk content length {len(chunk.content)} "
                f"exceeds max_chunk_size {max_chunk_size}"
            )


# ===========================================================================
# 15.2 — Property 5: Chunk Metadata Completeness
# ===========================================================================
# For any chunked document, every chunk has file_path, file_type,
# chunk_index in metadata, and all chunk_ids within the set are unique.
#
# **Validates: Requirements 2.6, 2.7**
# ===========================================================================


@given(
    content=st.text(min_size=1, max_size=3000),
    file_type=st.sampled_from([FileType.JAVA, FileType.XML, FileType.MARKDOWN]),
)
@settings(max_examples=50)
def test_chunk_metadata_completeness(content: str, file_type: FileType):
    """Property 5 — every chunk has required metadata and unique IDs."""
    doc = ParsedDocument(
        file_path="meta_test_file",
        file_type=file_type,
        content=content,
    )

    if file_type == FileType.JAVA:
        chunker = CodeAwareChunker(max_chunk_size=1500, overlap=200)
    elif file_type == FileType.XML:
        chunker = ConfigChunker(max_chunk_size=1000)
    else:
        chunker = DocumentChunker(max_chunk_size=1000, overlap=150)

    chunks = chunker.chunk(doc)

    chunk_ids = set()
    for chunk in chunks:
        meta = chunk.metadata
        assert "file_path" in meta, "Missing file_path in chunk metadata"
        assert "file_type" in meta, "Missing file_type in chunk metadata"
        assert "chunk_index" in meta, "Missing chunk_index in chunk metadata"
        assert chunk.chunk_id not in chunk_ids, f"Duplicate chunk_id: {chunk.chunk_id}"
        chunk_ids.add(chunk.chunk_id)


# ===========================================================================
# 15.3 — Property 6: Embedding Determinism
# ===========================================================================
# Same text always produces the same vector.
# SKIPPED: requires sentence-transformers model download.
#
# **Validates: Requirements 3.3, 3.4**
# ===========================================================================


@pytest.mark.skip(reason="Requires sentence-transformers model download")
@given(text=st.text(min_size=1, max_size=500))
@settings(max_examples=50)
def test_embedding_determinism(text: str):
    """Property 6 — same text always produces the same vector."""
    from app.embeddings import EmbeddingService

    svc = EmbeddingService()
    vec1 = svc.embed_query(text)
    vec2 = svc.embed_query(text)
    assert vec1 == vec2, "Embedding is not deterministic for the same input"


# ===========================================================================
# 15.4 — Property 1: Ingestion Completeness Invariant
# ===========================================================================
# For any set of files (some valid, some invalid), processed + errors = total.
# We mock the ingestion pipeline components to avoid real I/O.
#
# **Validates: Requirements 5.4**
# ===========================================================================


@given(
    valid_count=st.integers(min_value=0, max_value=20),
    invalid_count=st.integers(min_value=0, max_value=10),
)
@settings(max_examples=50)
def test_ingestion_completeness_invariant(valid_count: int, invalid_count: int):
    """Property 1 — processed + errors = total files."""
    import tempfile
    from pathlib import Path

    total = valid_count + invalid_count
    assume(total > 0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        for i in range(total):
            (tmp_path / f"file_{i}.java").write_text(
                f"public class File{i} {{}}", encoding="utf-8"
            )

        from unittest.mock import patch, MagicMock as MM

        mock_embed = MM()
        mock_embed.embed_texts.return_value = [[0.1] * 384]

        mock_vs = MM()
        mock_vs.upsert.return_value = None
        mock_vs.delete_collection.return_value = None

        call_count = {"n": 0}

        def side_effect_process(file_path, chunk_size, chunk_overlap, embedding_service, vector_store):
            call_count["n"] += 1
            # Make the last `invalid_count` files raise an error
            if call_count["n"] > valid_count:
                raise RuntimeError("Simulated parse failure")
            return 1

        from app.ingestion import ingest_codebase

        cfg = IngestionConfig(
            source_dir=str(tmp_path),
            file_extensions=[".java"],
            chunk_size=1500,
            chunk_overlap=200,
        )

        with patch("app.ingestion._process_single_file", side_effect=side_effect_process):
            result = ingest_codebase(cfg, mock_embed, mock_vs)

        assert result.files_processed + len(result.errors) == total, (
            f"Invariant violated: {result.files_processed} processed + "
            f"{len(result.errors)} errors != {total} total"
        )


# ===========================================================================
# 15.5 — Property 11: Input Validation Rejection
# ===========================================================================
# Invalid configs / requests are always rejected with ValidationError.
#
# **Validates: Requirements 6.2, 6.3, 10.2, 10.3, 10.4**
# ===========================================================================


@given(chunk_size=st.integers().filter(lambda x: x < 200 or x > 5000))
@settings(max_examples=50)
def test_invalid_chunk_size_rejected(chunk_size: int):
    """Property 11a — chunk_size outside [200, 5000] raises ValidationError."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        with pytest.raises(ValidationError):
            IngestionConfig(source_dir=tmp_dir, chunk_size=chunk_size)


@given(
    chunk_size=st.integers(min_value=200, max_value=5000),
    chunk_overlap=st.integers(min_value=0, max_value=10000),
)
@settings(max_examples=50)
def test_invalid_chunk_overlap_rejected(chunk_size: int, chunk_overlap: int):
    """Property 11b — chunk_overlap >= chunk_size raises ValidationError."""
    import tempfile

    assume(chunk_overlap >= chunk_size)
    with tempfile.TemporaryDirectory() as tmp_dir:
        with pytest.raises(ValidationError):
            IngestionConfig(
                source_dir=tmp_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )


# Strategy for generating queries that are either empty or exceed 10000 chars.
# Hypothesis st.text max_size is limited, so we build long strings via st.binary.
_invalid_query_strategy = st.one_of(
    st.just(""),
    st.just("   "),
    st.integers(min_value=10001, max_value=12000).map(lambda n: "x" * n),
)


@given(query=_invalid_query_strategy)
@settings(max_examples=50)
def test_invalid_query_rejected(query: str):
    """Property 11c — empty or >10000 char query raises ValidationError."""
    with pytest.raises(ValidationError):
        ChatRequest(query=query)


@given(
    mode=st.text(min_size=1, max_size=20).filter(lambda m: m not in ("kt", "debug")),
)
@settings(max_examples=50)
def test_invalid_mode_rejected(mode: str):
    """Property 11d — mode not in ('kt', 'debug') raises ValidationError."""
    with pytest.raises(ValidationError):
        ChatRequest(query="valid query", mode=mode)


@given(
    top_k=st.integers().filter(lambda x: x < 1 or x > 30),
)
@settings(max_examples=50)
def test_invalid_top_k_rejected(top_k: int):
    """Property 11e — top_k outside [1, 30] raises ValidationError."""
    with pytest.raises(ValidationError):
        ChatRequest(query="valid query", top_k=top_k)


# ===========================================================================
# 15.6 — Property 12: Stack Trace Extraction
# ===========================================================================
# For any well-formed Java stack trace string, extract_stack_references
# returns correct references.
#
# **Validates: Requirements 8.3**
# ===========================================================================

# Strategy: generate well-formed Java stack trace lines
_java_identifier = st.from_regex(r"[A-Z][a-zA-Z0-9]{2,15}", fullmatch=True)
_java_method = st.from_regex(r"[a-z][a-zA-Z0-9]{2,15}", fullmatch=True)
_java_line_no = st.integers(min_value=1, max_value=9999)


@st.composite
def java_stack_trace_line(draw):
    """Generate a single well-formed Java stack trace line."""
    pkg = draw(st.from_regex(r"com\.[a-z]{3,8}\.[a-z]{3,8}", fullmatch=True))
    cls = draw(_java_identifier)
    method = draw(_java_method)
    line_no = draw(_java_line_no)
    return (
        f"    at {pkg}.{cls}.{method}({cls}.java:{line_no})",
        cls,
        method,
        line_no,
    )


@given(
    lines=st.lists(java_stack_trace_line(), min_size=1, max_size=10),
)
@settings(max_examples=50)
def test_stack_trace_extraction(lines):
    """Property 12 — well-formed Java traces yield correct references."""
    trace_text = "java.lang.NullPointerException: test\n"
    trace_text += "\n".join(line for line, _, _, _ in lines)

    refs = extract_stack_references(trace_text)

    # Filter to only java-language refs (ignore the generic NullPointerException match)
    java_refs = [r for r in refs if r["language"] == "java"]

    expected_classes = {cls for _, cls, _, _ in lines}
    expected_methods = {method for _, _, method, _ in lines}

    found_classes = {r["class_name"] for r in java_refs}
    found_methods = {r["method_name"] for r in java_refs}

    assert expected_classes == found_classes, (
        f"Expected classes {expected_classes}, got {found_classes}"
    )
    assert expected_methods <= found_methods, (
        f"Expected methods {expected_methods} not all found in {found_methods}"
    )

    for ref in java_refs:
        assert ref["line_number"] > 0
        assert ref["file_name"].endswith(".java")


# ===========================================================================
# 15.7 — Property 17: Prompt Token Limit
# ===========================================================================
# For any query and set of chunks, the prompt built by RAGEngine._build_prompt
# never exceeds max_tokens (estimated as len/4).
#
# **Validates: Requirements 9.2, 9.3**
# ===========================================================================

_chunk_strategy = st.fixed_dictionaries({
    "content": st.text(min_size=1, max_size=500),
    "metadata": st.fixed_dictionaries({
        "file_path": st.just("src/Example.java"),
        "start_line": st.just(1),
        "end_line": st.just(50),
    }),
})


@given(
    query=st.text(min_size=1, max_size=500),
    chunks=st.lists(_chunk_strategy, min_size=0, max_size=20),
    max_tokens=st.integers(min_value=100, max_value=8000),
)
@settings(max_examples=50)
def test_prompt_token_limit(query: str, chunks: list, max_tokens: int):
    """Property 17 — prompt never exceeds max_tokens (estimated as len/4)."""
    engine = RAGEngine(
        embedding_service=MagicMock(),
        vector_store=MagicMock(),
        llm_client=MagicMock(),
        max_tokens=max_tokens,
    )

    prompt = engine._build_prompt(query, chunks, QueryMode.KT)
    estimated_tokens = len(prompt) / 4

    assert estimated_tokens <= max_tokens, (
        f"Prompt estimated tokens {estimated_tokens:.0f} exceeds max_tokens {max_tokens}"
    )


# ===========================================================================
# 15.8 — Property 15: Mode-Specific Prompt Instructions
# ===========================================================================
# KT prompts contain architecture-related terms.
# Debug prompts contain analysis-related terms.
#
# **Validates: Requirements 7.2, 8.5**
# ===========================================================================

_KT_TERMS = {"architecture", "module", "design", "flow", "onboarding"}
_DEBUG_TERMS = {"debug", "stack trace", "root cause", "error", "analysis"}


@given(
    query=st.text(min_size=1, max_size=300),
    chunks=st.lists(_chunk_strategy, min_size=1, max_size=5),
)
@settings(max_examples=50)
def test_mode_specific_prompt_instructions(query: str, chunks: list):
    """Property 15 — KT prompts have architecture terms, debug prompts have analysis terms."""
    # Verify the system prompts contain the expected domain terms
    kt_lower = KT_SYSTEM_PROMPT.lower()
    assert any(term in kt_lower for term in _KT_TERMS), (
        f"KT system prompt missing architecture-related terms: {KT_SYSTEM_PROMPT}"
    )

    debug_lower = DEBUG_SYSTEM_PROMPT.lower()
    assert any(term in debug_lower for term in _DEBUG_TERMS), (
        f"Debug system prompt missing analysis-related terms: {DEBUG_SYSTEM_PROMPT}"
    )
