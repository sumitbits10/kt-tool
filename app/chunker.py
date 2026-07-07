"""Chunking engine for splitting parsed documents into embeddable chunks.

Provides three strategies:
- CodeAwareChunker  – splits source code by function/class boundaries
- ConfigChunker     – splits config files by logical sections
- DocumentChunker   – splits docs/text by paragraphs with overlap

All chunkers guarantee: len(chunk.content) <= max_chunk_size.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from app.models import Chunk, FileType, ParsedDocument


# ---------------------------------------------------------------------------
# File-type groupings used by select_chunker
# ---------------------------------------------------------------------------

_SOURCE_CODE_TYPES: set[FileType] = {
    FileType.JAVA, FileType.PYTHON, FileType.JAVASCRIPT, FileType.TYPESCRIPT,
    FileType.CSHARP, FileType.GO, FileType.RUST, FileType.CPP,
    FileType.RUBY, FileType.PHP, FileType.KOTLIN, FileType.SWIFT,
    FileType.SCALA, FileType.JSP, FileType.HTML, FileType.CSS,
    FileType.DOCKERFILE, FileType.MAKEFILE, FileType.SHELL,
    FileType.GENERIC_CODE,
}

_CONFIG_TYPES: set[FileType] = {
    FileType.XML, FileType.JSON, FileType.YAML, FileType.TOML,
    FileType.PROPERTIES, FileType.ENV, FileType.INI,
}

_DOCUMENT_TYPES: set[FileType] = {
    FileType.PDF, FileType.MARKDOWN, FileType.TEXT,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_lines(text: str, start: int) -> tuple[int, int]:
    """Return (start_line, end_line) for *text* assuming it begins at *start* (1-based)."""
    if not text:
        return (start, start)
    line_count = text.count("\n")
    # If text ends with newline the last "line" is empty – don't count it.
    return (start, start + line_count)


def _split_with_overlap(text: str, max_size: int, overlap: int) -> list[str]:
    """Split *text* into pieces of at most *max_size* chars with *overlap* overlap.

    Tries to break on newline boundaries when possible.
    Guarantees every returned piece has len <= max_size.
    """
    if not text:
        return []
    if len(text) <= max_size:
        return [text]

    pieces: list[str] = []
    pos = 0
    while pos < len(text):
        end = min(pos + max_size, len(text))
        piece = text[pos:end]
        pieces.append(piece)
        if end >= len(text):
            break
        # Next piece starts overlap chars before the end of this one
        next_pos = end - overlap
        if next_pos <= pos:
            next_pos = pos + 1  # safety: always advance at least 1 char
        pos = next_pos
    return pieces


def _make_chunk_id(file_path: str, chunk_index: int) -> str:
    return f"{file_path}::{chunk_index}"


def _find_line_offset(full_content: str, substring_start: int) -> int:
    """Return the 1-based line number where *substring_start* falls in *full_content*."""
    return full_content[:substring_start].count("\n") + 1


# ---------------------------------------------------------------------------
# 4.1 – ChunkingStrategy base class
# ---------------------------------------------------------------------------

class ChunkingStrategy(ABC):
    """Abstract base for all chunking strategies."""

    @abstractmethod
    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        """Split *doc* into a list of Chunk objects."""
        ...


# ---------------------------------------------------------------------------
# 4.2 – CodeAwareChunker
# ---------------------------------------------------------------------------

# Regex patterns that match common function/class declaration lines across
# many languages.  Each pattern is tried in order; the first match wins.
_CODE_BOUNDARY_RE = re.compile(
    r"(?m)^[ \t]*(?:"
    # Java / C# / Kotlin / Scala / Swift – class or interface
    r"(?:(?:public|private|protected|internal|abstract|final|static|sealed|open|data)\s+)*"
    r"(?:class|interface|enum|struct|object|trait)\s+\w+"
    r"|"
    # Java / C# / Kotlin / Swift / Scala – method
    r"(?:(?:public|private|protected|internal|abstract|final|static|override|suspend|async)\s+)*"
    r"(?:\w+(?:<[^>]*>)?(?:\[\])?\s+)+\w+\s*\([^)]*\)"
    r"|"
    # Python – def / class
    r"(?:async\s+)?def\s+\w+\s*\("
    r"|"
    r"class\s+\w+.*:"
    r"|"
    # JS / TS – function / class / arrow const
    r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+\w+"
    r"|"
    r"(?:export\s+)?(?:default\s+)?class\s+\w+"
    r"|"
    r"(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s+)?\("
    r"|"
    # Go – func
    r"func\s+(?:\(\w+\s+\*?\w+\)\s+)?\w+\s*\("
    r"|"
    # Rust – fn / impl / struct / enum
    r"(?:pub\s+)?(?:async\s+)?fn\s+\w+"
    r"|"
    r"(?:pub\s+)?(?:impl|struct|enum|trait)\s+\w+"
    r"|"
    # C / C++ – function-like (return_type name(...))
    r"(?:\w+[\w\s\*&:<>,]*)\s+\w+\s*\([^)]*\)\s*\{"
    r"|"
    # Ruby – def / class / module
    r"(?:def|class|module)\s+\w+"
    r"|"
    # PHP – function / class
    r"(?:public|private|protected|static)?\s*function\s+\w+"
    r"|"
    r"class\s+\w+"
    r")"
)

# Lightweight patterns to extract class_name / method_name from a boundary line.
_CLASS_NAME_RE = re.compile(
    r"(?:class|interface|enum|struct|object|trait|impl|module)\s+(\w+)"
)
_METHOD_NAME_RE = re.compile(
    r"(?:def|func|fn|function)\s+(\w+)"
)


class CodeAwareChunker(ChunkingStrategy):
    """Split source code by function/class boundaries.

    * Keeps function bodies intact when they fit within *max_chunk_size*.
    * Splits with *overlap* when a single block exceeds *max_chunk_size*.
    """

    def __init__(self, max_chunk_size: int = 1500, overlap: int = 200) -> None:
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap

    # ----- public API -----

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        content = doc.content
        if not content:
            return []

        blocks = self._split_by_boundaries(content)
        chunks: list[Chunk] = []
        idx = 0

        for block_text, block_start_offset in blocks:
            if not block_text.strip():
                continue

            start_line = _find_line_offset(content, block_start_offset)

            if len(block_text) <= self.max_chunk_size:
                end_line = start_line + block_text.count("\n")
                meta = self._build_metadata(doc, idx, block_text, start_line, end_line)
                chunks.append(Chunk(
                    chunk_id=_make_chunk_id(doc.file_path, idx),
                    content=block_text,
                    metadata=meta,
                    start_line=start_line,
                    end_line=end_line,
                ))
                idx += 1
            else:
                # Block too large – split with overlap
                pieces = _split_with_overlap(block_text, self.max_chunk_size, self.overlap)
                piece_offset = 0
                for piece in pieces:
                    sl = start_line + block_text[:piece_offset].count("\n")
                    el = sl + piece.count("\n")
                    meta = self._build_metadata(doc, idx, piece, sl, el)
                    chunks.append(Chunk(
                        chunk_id=_make_chunk_id(doc.file_path, idx),
                        content=piece,
                        metadata=meta,
                        start_line=sl,
                        end_line=el,
                    ))
                    idx += 1
                    piece_offset += len(piece) - self.overlap
                    if piece_offset < 0:
                        piece_offset = 0

        return chunks

    # ----- internals -----

    def _split_by_boundaries(self, content: str) -> list[tuple[str, int]]:
        """Return list of (block_text, start_char_offset) split on code boundaries."""
        matches = list(_CODE_BOUNDARY_RE.finditer(content))
        if not matches:
            return [(content, 0)]

        blocks: list[tuple[str, int]] = []
        # Text before the first boundary
        if matches[0].start() > 0:
            blocks.append((content[: matches[0].start()], 0))

        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            blocks.append((content[start:end], start))

        return blocks

    @staticmethod
    def _build_metadata(
        doc: ParsedDocument, idx: int, text: str, start_line: int, end_line: int,
    ) -> dict:
        meta: dict = {
            "file_path": doc.file_path,
            "file_type": doc.file_type.value,
            "chunk_index": idx,
            "start_line": start_line,
            "end_line": end_line,
        }
        # Try to extract class_name / method_name from the first few lines
        header = text[:300]
        cm = _CLASS_NAME_RE.search(header)
        if cm:
            meta["class_name"] = cm.group(1)
        mm = _METHOD_NAME_RE.search(header)
        if mm:
            meta["method_name"] = mm.group(1)
        return meta


# ---------------------------------------------------------------------------
# 4.3 – ConfigChunker
# ---------------------------------------------------------------------------

# Regex to find top-level XML child elements (immediate children of root).
_XML_TOP_ELEMENT_RE = re.compile(
    r"(<(\w[\w\-.:]*)[^>]*(?:/>|>.*?</\2>))", re.DOTALL
)

# Regex to detect XML content (starts with < after optional whitespace/BOM).
_XML_DETECT_RE = re.compile(r"^\s*<")


class ConfigChunker(ChunkingStrategy):
    """Split config files by logical sections.

    * XML  – top-level child elements
    * JSON / YAML – top-level keys
    * properties / env / ini – group related keys by prefix
    """

    def __init__(self, max_chunk_size: int = 1000) -> None:
        self.max_chunk_size = max_chunk_size

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        content = doc.content
        if not content:
            return []

        ft = doc.file_type
        if ft == FileType.XML:
            sections = self._split_xml(content)
        elif ft in (FileType.JSON, FileType.YAML, FileType.TOML):
            sections = self._split_top_level_keys(content)
        elif ft in (FileType.PROPERTIES, FileType.ENV, FileType.INI):
            sections = self._split_by_prefix(content)
        else:
            # Fallback – treat as line-grouped text
            sections = self._split_top_level_keys(content)

        return self._sections_to_chunks(doc, sections)

    # ----- XML -----

    def _split_xml(self, content: str) -> list[str]:
        """Split XML by top-level child elements."""
        # Find the root element opening tag
        root_open = re.search(r"<(\w[\w\-.:]*)[^>]*>", content)
        if not root_open:
            return [content] if content.strip() else []

        # Everything before the first child element (XML declaration, root open)
        header = content[: root_open.end()]
        body = content[root_open.end():]

        # Find top-level child elements in the body
        elements = _XML_TOP_ELEMENT_RE.findall(body)
        if not elements:
            return [content] if content.strip() else []

        sections: list[str] = []
        if header.strip():
            sections.append(header)
        for elem_tuple in elements:
            sections.append(elem_tuple[0])
        return sections

    # ----- JSON / YAML / TOML -----

    def _split_top_level_keys(self, content: str) -> list[str]:
        """Split by top-level keys using a simple heuristic:
        lines that start at column 0 with a non-whitespace char begin a new section.
        """
        lines = content.split("\n")
        sections: list[str] = []
        current: list[str] = []

        for line in lines:
            # A new top-level key starts at column 0 and is not blank
            if line and not line[0].isspace() and current:
                sections.append("\n".join(current))
                current = [line]
            else:
                current.append(line)

        if current:
            sections.append("\n".join(current))
        return sections

    # ----- properties / env / ini -----

    def _split_by_prefix(self, content: str) -> list[str]:
        """Group lines by key prefix (part before the first dot or underscore)."""
        lines = content.split("\n")
        groups: list[list[str]] = []
        current_prefix: str | None = None
        current_group: list[str] = []

        for line in lines:
            stripped = line.strip()
            # Skip blank lines and comments – attach to current group
            if not stripped or stripped.startswith("#") or stripped.startswith(";"):
                current_group.append(line)
                continue

            # Extract key
            key_match = re.match(r"([A-Za-z_][\w]*)", stripped)
            if key_match:
                key = key_match.group(1)
                # Prefix is part before first dot or underscore
                prefix_match = re.match(r"([A-Za-z]+)", key)
                prefix = prefix_match.group(1) if prefix_match else key
            else:
                prefix = ""

            if current_prefix is not None and prefix != current_prefix and current_group:
                groups.append(current_group)
                current_group = []

            current_prefix = prefix
            current_group.append(line)

        if current_group:
            groups.append(current_group)

        return ["\n".join(g) for g in groups]

    # ----- common -----

    def _sections_to_chunks(self, doc: ParsedDocument, sections: list[str]) -> list[Chunk]:
        """Convert raw text sections into Chunk objects, splitting oversized sections."""
        chunks: list[Chunk] = []
        idx = 0
        line_offset = 1

        for section in sections:
            if not section.strip():
                line_offset += section.count("\n") + 1
                continue

            if len(section) <= self.max_chunk_size:
                end_line = line_offset + section.count("\n")
                chunks.append(Chunk(
                    chunk_id=_make_chunk_id(doc.file_path, idx),
                    content=section,
                    metadata={
                        "file_path": doc.file_path,
                        "file_type": doc.file_type.value,
                        "chunk_index": idx,
                        "start_line": line_offset,
                        "end_line": end_line,
                    },
                    start_line=line_offset,
                    end_line=end_line,
                ))
                idx += 1
            else:
                # Section too large – split with no overlap for config
                pieces = _split_with_overlap(section, self.max_chunk_size, 0)
                piece_char = 0
                for piece in pieces:
                    sl = line_offset + section[:piece_char].count("\n")
                    el = sl + piece.count("\n")
                    chunks.append(Chunk(
                        chunk_id=_make_chunk_id(doc.file_path, idx),
                        content=piece,
                        metadata={
                            "file_path": doc.file_path,
                            "file_type": doc.file_type.value,
                            "chunk_index": idx,
                            "start_line": sl,
                            "end_line": el,
                        },
                        start_line=sl,
                        end_line=el,
                    ))
                    idx += 1
                    piece_char += len(piece)

            line_offset += section.count("\n") + 1

        return chunks


# ---------------------------------------------------------------------------
# 4.4 – DocumentChunker
# ---------------------------------------------------------------------------


class DocumentChunker(ChunkingStrategy):
    """Split PDF / markdown / text documents by paragraphs with overlap.

    * Paragraphs are detected by double-newline boundaries.
    * Small paragraphs are merged until reaching *max_chunk_size*.
    * Overlap is applied between chunks.
    """

    def __init__(self, max_chunk_size: int = 1000, overlap: int = 150) -> None:
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        content = doc.content
        if not content:
            return []

        paragraphs = re.split(r"\n\s*\n", content)
        # Filter out empty paragraphs
        paragraphs = [p for p in paragraphs if p.strip()]

        if not paragraphs:
            return []

        # Merge small paragraphs into chunks up to max_chunk_size
        merged: list[str] = []
        current = ""
        for para in paragraphs:
            # If a single paragraph exceeds max_chunk_size, it will be split later
            candidate = (current + "\n\n" + para) if current else para
            if len(candidate) <= self.max_chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = para
        if current:
            merged.append(current)

        # Now build chunks, applying overlap
        chunks: list[Chunk] = []
        idx = 0

        for i, block in enumerate(merged):
            if len(block) <= self.max_chunk_size:
                # Apply overlap: prepend tail of previous block
                if i > 0 and self.overlap > 0:
                    prev_tail = merged[i - 1][-self.overlap:]
                    combined = prev_tail + "\n\n" + block
                    if len(combined) <= self.max_chunk_size:
                        block = combined
                    else:
                        # Trim overlap to fit
                        available = self.max_chunk_size - len(block) - 2  # 2 for \n\n
                        if available > 0:
                            block = merged[i - 1][-available:] + "\n\n" + block

                # Final safety: ensure we never exceed max_chunk_size
                if len(block) > self.max_chunk_size:
                    block = block[:self.max_chunk_size]

                start_line = self._find_start_line(content, block, idx)
                end_line = start_line + block.count("\n")
                chunks.append(Chunk(
                    chunk_id=_make_chunk_id(doc.file_path, idx),
                    content=block,
                    metadata={
                        "file_path": doc.file_path,
                        "file_type": doc.file_type.value,
                        "chunk_index": idx,
                        "start_line": start_line,
                        "end_line": end_line,
                    },
                    start_line=start_line,
                    end_line=end_line,
                ))
                idx += 1
            else:
                # Block still too large (single huge paragraph) – force split
                pieces = _split_with_overlap(block, self.max_chunk_size, self.overlap)
                for piece in pieces:
                    start_line = self._find_start_line(content, piece, idx)
                    end_line = start_line + piece.count("\n")
                    chunks.append(Chunk(
                        chunk_id=_make_chunk_id(doc.file_path, idx),
                        content=piece,
                        metadata={
                            "file_path": doc.file_path,
                            "file_type": doc.file_type.value,
                            "chunk_index": idx,
                            "start_line": start_line,
                            "end_line": end_line,
                        },
                        start_line=start_line,
                        end_line=end_line,
                    ))
                    idx += 1

        return chunks

    @staticmethod
    def _find_start_line(full_content: str, block: str, chunk_index: int) -> int:
        """Best-effort line number for a block within the full content."""
        # Try to find the block (or its beginning) in the content
        search_key = block[:80] if len(block) > 80 else block
        pos = full_content.find(search_key)
        if pos >= 0:
            return full_content[:pos].count("\n") + 1
        return 1


# ---------------------------------------------------------------------------
# 4.5 – select_chunker
# ---------------------------------------------------------------------------


def select_chunker(file_type: FileType) -> ChunkingStrategy:
    """Return the appropriate chunker for the given file type.

    * Source code types → CodeAwareChunker
    * Config types (XML/JSON/YAML/properties/env/ini) → ConfigChunker
    * Document types (PDF/markdown/text) → DocumentChunker
    * Unknown → DocumentChunker (fallback)
    """
    if file_type in _SOURCE_CODE_TYPES:
        return CodeAwareChunker()
    if file_type in _CONFIG_TYPES:
        return ConfigChunker()
    if file_type in _DOCUMENT_TYPES:
        return DocumentChunker()
    # Fallback
    return DocumentChunker()
