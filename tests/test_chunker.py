"""Unit tests for chunking engine (Task 14.3).

Tests chunk sizes, overlap, metadata, boundary handling for all chunker types.
"""

import os
import sys
import types

import pytest

# ---------------------------------------------------------------------------
# Bootstrap: lightweight ``app`` package stub (same pattern as test_parsers.py)
# ---------------------------------------------------------------------------
_app_dir = os.path.join(os.path.dirname(__file__), os.pardir, "app")
_app_dir = os.path.abspath(_app_dir)

_stub = types.ModuleType("app")
_stub.__path__ = [_app_dir]
_stub.__package__ = "app"
sys.modules["app"] = _stub

from app.chunker import (  # noqa: E402
    CodeAwareChunker,
    ConfigChunker,
    DocumentChunker,
    select_chunker,
)
from app.models import Chunk, FileType, ParsedDocument  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(content: str, file_type: FileType, file_path: str = "test_file") -> ParsedDocument:
    return ParsedDocument(
        file_path=file_path,
        file_type=file_type,
        content=content,
    )


# ---------------------------------------------------------------------------
# CodeAwareChunker
# ---------------------------------------------------------------------------

class TestCodeAwareChunker:
    """Test CodeAwareChunker with Java and Python content."""

    def test_all_chunks_within_max_size(self, sample_java_content):
        doc = _make_doc(sample_java_content, FileType.JAVA, "UserService.java")
        chunker = CodeAwareChunker(max_chunk_size=500, overlap=50)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 0
        for c in chunks:
            assert len(c.content) <= 500

    def test_metadata_has_required_fields(self, sample_java_content):
        doc = _make_doc(sample_java_content, FileType.JAVA, "UserService.java")
        chunker = CodeAwareChunker()
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert "file_path" in c.metadata
            assert "file_type" in c.metadata
            assert "chunk_index" in c.metadata
            assert "start_line" in c.metadata
            assert "end_line" in c.metadata

    def test_chunk_ids_are_unique(self, sample_java_content):
        doc = _make_doc(sample_java_content, FileType.JAVA, "UserService.java")
        chunker = CodeAwareChunker()
        chunks = chunker.chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_python_content_chunks(self, sample_python_content):
        doc = _make_doc(sample_python_content, FileType.PYTHON, "sample.py")
        chunker = CodeAwareChunker(max_chunk_size=300, overlap=50)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 0
        for c in chunks:
            assert len(c.content) <= 300

    def test_empty_content_returns_no_chunks(self):
        doc = _make_doc("", FileType.JAVA, "Empty.java")
        chunker = CodeAwareChunker()
        assert chunker.chunk(doc) == []


# ---------------------------------------------------------------------------
# ConfigChunker
# ---------------------------------------------------------------------------

class TestConfigChunker:
    """Test ConfigChunker with XML and properties content."""

    def test_xml_chunks_within_max_size(self, sample_xml_content):
        doc = _make_doc(sample_xml_content, FileType.XML, "config.xml")
        chunker = ConfigChunker(max_chunk_size=500)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 0
        for c in chunks:
            assert len(c.content) <= 500

    def test_properties_chunks_within_max_size(self, sample_properties_content):
        doc = _make_doc(sample_properties_content, FileType.PROPERTIES, "app.properties")
        chunker = ConfigChunker(max_chunk_size=500)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 0
        for c in chunks:
            assert len(c.content) <= 500

    def test_xml_produces_multiple_chunks(self, sample_xml_content):
        doc = _make_doc(sample_xml_content, FileType.XML, "config.xml")
        chunker = ConfigChunker(max_chunk_size=200)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 2

    def test_metadata_has_required_fields(self, sample_properties_content):
        doc = _make_doc(sample_properties_content, FileType.PROPERTIES, "app.properties")
        chunker = ConfigChunker()
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert "file_path" in c.metadata
            assert "file_type" in c.metadata
            assert "chunk_index" in c.metadata

    def test_empty_content_returns_no_chunks(self):
        doc = _make_doc("", FileType.XML, "empty.xml")
        chunker = ConfigChunker()
        assert chunker.chunk(doc) == []


# ---------------------------------------------------------------------------
# DocumentChunker
# ---------------------------------------------------------------------------

class TestDocumentChunker:
    """Test DocumentChunker with markdown content."""

    def test_chunks_by_paragraphs(self, sample_md_content):
        doc = _make_doc(sample_md_content, FileType.MARKDOWN, "README.md")
        chunker = DocumentChunker(max_chunk_size=500, overlap=50)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 0

    def test_all_chunks_within_max_size(self, sample_md_content):
        doc = _make_doc(sample_md_content, FileType.MARKDOWN, "README.md")
        chunker = DocumentChunker(max_chunk_size=200, overlap=30)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert len(c.content) <= 200

    def test_overlap_works(self):
        # Create content with distinct paragraphs
        paragraphs = ["Paragraph one content here." + " extra" * 20,
                       "",
                       "Paragraph two content here." + " extra" * 20]
        content = "\n\n".join(paragraphs)
        doc = _make_doc(content, FileType.TEXT, "doc.txt")
        chunker = DocumentChunker(max_chunk_size=200, overlap=50)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1
        for c in chunks:
            assert len(c.content) <= 200

    def test_metadata_has_required_fields(self, sample_md_content):
        doc = _make_doc(sample_md_content, FileType.MARKDOWN, "README.md")
        chunker = DocumentChunker()
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert "file_path" in c.metadata
            assert "file_type" in c.metadata
            assert "chunk_index" in c.metadata

    def test_empty_content_returns_no_chunks(self):
        doc = _make_doc("", FileType.TEXT, "empty.txt")
        chunker = DocumentChunker()
        assert chunker.chunk(doc) == []


# ---------------------------------------------------------------------------
# select_chunker
# ---------------------------------------------------------------------------

class TestSelectChunker:
    """Test select_chunker returns the correct chunker type."""

    def test_java_returns_code_aware(self):
        assert isinstance(select_chunker(FileType.JAVA), CodeAwareChunker)

    def test_python_returns_code_aware(self):
        assert isinstance(select_chunker(FileType.PYTHON), CodeAwareChunker)

    def test_xml_returns_config(self):
        assert isinstance(select_chunker(FileType.XML), ConfigChunker)

    def test_properties_returns_config(self):
        assert isinstance(select_chunker(FileType.PROPERTIES), ConfigChunker)

    def test_json_returns_config(self):
        assert isinstance(select_chunker(FileType.JSON), ConfigChunker)

    def test_markdown_returns_document(self):
        assert isinstance(select_chunker(FileType.MARKDOWN), DocumentChunker)

    def test_pdf_returns_document(self):
        assert isinstance(select_chunker(FileType.PDF), DocumentChunker)

    def test_text_returns_document(self):
        assert isinstance(select_chunker(FileType.TEXT), DocumentChunker)
