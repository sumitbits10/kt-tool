"""Data models for the KT & Debug Assistant."""

from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class FileType(Enum):
    """Supported file types for parsing and chunking."""

    # Source code
    JAVA = "java"
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    CSHARP = "csharp"
    GO = "go"
    RUST = "rust"
    CPP = "cpp"
    RUBY = "ruby"
    PHP = "php"
    KOTLIN = "kotlin"
    SWIFT = "swift"
    SCALA = "scala"
    # Web / templates
    JSP = "jsp"
    HTML = "html"
    CSS = "css"
    # Config / data
    XML = "xml"
    JSON = "json"
    YAML = "yaml"
    TOML = "toml"
    PROPERTIES = "properties"
    ENV = "env"
    INI = "ini"
    # Build / infra
    DOCKERFILE = "dockerfile"
    MAKEFILE = "makefile"
    SHELL = "shell"
    # Docs
    PDF = "pdf"
    MARKDOWN = "markdown"
    TEXT = "text"
    # Catch-all
    GENERIC_CODE = "generic_code"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ParsedDocument:
    """Uniform representation of a parsed file."""

    file_path: str
    file_type: FileType
    content: str
    language: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """A segment of a parsed document ready for embedding."""

    chunk_id: str
    content: str
    metadata: dict
    start_line: int
    end_line: int


# ---------------------------------------------------------------------------
# Pydantic models – API request / response
# ---------------------------------------------------------------------------


class IngestionConfig(BaseModel):
    """Configuration for the codebase ingestion pipeline."""

    source_dir: str
    doc_dir: str | None = None
    file_extensions: list[str] = [
        ".java", ".py", ".js", ".ts", ".jsx", ".tsx", ".cs", ".go", ".rs",
        ".cpp", ".c", ".h", ".hpp", ".rb", ".php", ".kt", ".swift", ".scala",
        ".xml", ".json", ".yaml", ".yml", ".toml", ".properties", ".env", ".ini",
        ".html", ".css", ".jsp", ".sh", ".bat", ".ps1",
        ".md", ".txt", ".dockerfile",
    ]
    chunk_size: int = 1500
    chunk_overlap: int = 200
    clear_existing: bool = False

    @field_validator("source_dir")
    @classmethod
    def source_dir_must_exist(cls, v: str) -> str:
        import os

        if not os.path.isdir(v):
            raise ValueError(f"source_dir does not exist or is not a directory: {v}")
        return v

    @field_validator("chunk_size")
    @classmethod
    def chunk_size_in_range(cls, v: int) -> int:
        if v < 200 or v > 5000:
            raise ValueError("chunk_size must be between 200 and 5000")
        return v

    @field_validator("chunk_overlap")
    @classmethod
    def chunk_overlap_valid(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size")
        if chunk_size is not None and v >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v


class ChatMessage(BaseModel):
    """A single message in conversation history."""
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    """Incoming chat query."""

    query: str
    mode: str = "kt"
    top_k: int = 3
    history: list[ChatMessage] = []  # conversation history (last N messages)

    @field_validator("query")
    @classmethod
    def query_non_empty_and_bounded(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("query must not be empty")
        if len(v) > 10000:
            raise ValueError("query must not exceed 10000 characters")
        return v

    @field_validator("mode")
    @classmethod
    def mode_must_be_valid(cls, v: str) -> str:
        if v not in ("kt", "debug", "agent-kt", "agent-debug"):
            raise ValueError("mode must be 'kt', 'debug', 'agent-kt', or 'agent-debug'")
        return v

    @field_validator("top_k")
    @classmethod
    def top_k_in_range(cls, v: int) -> int:
        if v < 1 or v > 30:
            raise ValueError("top_k must be between 1 and 30")
        return v


class SourceReference(BaseModel):
    """A reference back to a source file used in an answer."""

    file_path: str
    start_line: int | None = None
    end_line: int | None = None
    snippet: str


class ChatResponse(BaseModel):
    """Response returned from the /chat endpoint."""

    answer: str
    sources: list[SourceReference]
    mode: str
    chunks_used: int


class IngestionResult(BaseModel):
    """Result summary of an ingestion run."""

    files_processed: int
    chunks_created: int
    errors: list[str]
    duration_seconds: float


class StatusResponse(BaseModel):
    """System health / status information."""

    ollama_available: bool
    ollama_model: str
    chromadb_chunks: int
    ingestion_complete: bool
    last_ingestion: str | None = None
