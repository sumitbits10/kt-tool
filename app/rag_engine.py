"""RAG Query Engine for the KT & Debug Assistant.

Orchestrates the retrieval-augmented generation pipeline for both
Knowledge Transfer (KT) and Debug modes.
"""

from dataclasses import dataclass
from enum import Enum

from app.embeddings import EmbeddingService
from app.llm_client import OllamaClient
from app.models import SourceReference
from app.stack_trace import extract_stack_references
from app.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Task 9.5 – System prompts
# ---------------------------------------------------------------------------

KT_SYSTEM_PROMPT = (
    "You are a knowledgeable codebase assistant helping with knowledge transfer "
    "and onboarding. Focus on explaining architecture, module interactions, "
    "data flows, design decisions, and key abstractions. When answering, "
    "reference specific files and components from the provided context. "
    "Help the developer understand how the system is structured, how modules "
    "connect, and the reasoning behind design choices."
)

DEBUG_SYSTEM_PROMPT = (
    "You are an expert debugging assistant. Analyze the provided stack trace "
    "or error log and identify the root cause. Reference specific code "
    "locations, class names, and method names from the provided context. "
    "Explain the error pattern, suggest likely causes, and recommend fixes. "
    "Focus on stack trace analysis, exception propagation, error handling "
    "paths, and configuration issues that may contribute to the failure."
)


# ---------------------------------------------------------------------------
# Task 9.1 – QueryMode enum, QueryResult dataclass, RAGEngine class
# ---------------------------------------------------------------------------


class QueryMode(Enum):
    """Supported RAG query modes."""

    KT = "kt"
    DEBUG = "debug"


@dataclass
class QueryResult:
    """Result returned from a RAG query."""

    answer: str
    sources: list[dict]
    mode: QueryMode


# Source/config file types used for debug-mode filtering
_SOURCE_CONFIG_TYPES = [
    "java", "python", "javascript", "typescript", "csharp", "go", "rust",
    "cpp", "ruby", "php", "kotlin", "swift", "scala",
    "xml", "properties", "yaml", "json",
]


class RAGEngine:
    """Retrieval-Augmented Generation engine for KT and Debug queries."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        llm_client: OllamaClient,
        max_tokens: int = 4096,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.max_tokens = max_tokens

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(self, user_query: str, mode: QueryMode, top_k: int = 10, history: list | None = None) -> QueryResult:
        """Execute a full RAG pipeline: embed → retrieve → prompt → generate."""
        query_embedding = self.embedding_service.embed_query(user_query)
        self._history = history or []

        if mode == QueryMode.DEBUG:
            return self._query_debug(user_query, query_embedding, top_k)
        return self._query_kt(user_query, query_embedding, top_k)

    # ------------------------------------------------------------------
    # Task 9.2 – KT mode query
    # ------------------------------------------------------------------

    def _query_kt(
        self, user_query: str, query_embedding: list[float], top_k: int
    ) -> QueryResult:
        """KT mode: broad retrieval across all file types."""
        chunks = self._retrieve(query_embedding, QueryMode.KT, top_k)
        prompt = self._build_prompt(user_query, chunks, QueryMode.KT)
        system_prompt = KT_SYSTEM_PROMPT
        answer = self.llm_client.generate(prompt, system_prompt=system_prompt)
        sources = self._build_sources(chunks)
        return QueryResult(answer=answer, sources=sources, mode=QueryMode.KT)

    # ------------------------------------------------------------------
    # Task 9.3 – Debug mode query
    # ------------------------------------------------------------------

    def _query_debug(
        self, user_query: str, query_embedding: list[float], top_k: int
    ) -> QueryResult:
        """Debug mode: source-code-prioritised retrieval with stack-trace re-ranking."""
        stack_refs = extract_stack_references(user_query)

        where_filter = {"file_type": {"$in": _SOURCE_CONFIG_TYPES}}
        chunks = self._retrieve(query_embedding, QueryMode.DEBUG, top_k, where_filter)

        # Re-rank: boost chunks that match referenced classes or methods
        if stack_refs:
            chunks = self._rerank_by_stack(chunks, stack_refs)

        prompt = self._build_prompt(user_query, chunks, QueryMode.DEBUG)
        system_prompt = DEBUG_SYSTEM_PROMPT
        answer = self.llm_client.generate(prompt, system_prompt=system_prompt)
        sources = self._build_sources(chunks)
        return QueryResult(answer=answer, sources=sources, mode=QueryMode.DEBUG)

    # ------------------------------------------------------------------
    # Retrieval helpers
    # ------------------------------------------------------------------

    def _retrieve(
        self,
        query_embedding: list[float],
        mode: QueryMode,
        top_k: int,
        where_filter: dict | None = None,
    ) -> list[dict]:
        """Retrieve relevant chunks from the vector store."""
        return self.vector_store.similarity_search(
            query_embedding, n_results=top_k, where_filter=where_filter
        )

    @staticmethod
    def _rerank_by_stack(chunks: list[dict], stack_refs: list[dict]) -> list[dict]:
        """Re-rank chunks so those matching stack-trace references appear first."""
        ref_classes = {r["class_name"].lower() for r in stack_refs if r.get("class_name")}
        ref_methods = {r["method_name"].lower() for r in stack_refs if r.get("method_name")}

        boosted: list[dict] = []
        rest: list[dict] = []

        for chunk in chunks:
            meta = chunk.get("metadata", {})
            content_lower = chunk.get("content", "").lower()
            class_name = meta.get("class_name", "").lower()
            method_name = meta.get("method_name", "").lower()

            matched = False
            if class_name and class_name in ref_classes:
                matched = True
            elif method_name and method_name in ref_methods:
                matched = True
            else:
                # Also check if any referenced name appears in the content
                for rc in ref_classes:
                    if rc and rc in content_lower:
                        matched = True
                        break
                if not matched:
                    for rm in ref_methods:
                        if rm and rm in content_lower:
                            matched = True
                            break

            if matched:
                boosted.append(chunk)
            else:
                rest.append(chunk)

        return boosted + rest

    # ------------------------------------------------------------------
    # Task 9.4 – Prompt building with truncation
    # ------------------------------------------------------------------

    def _build_prompt(self, query: str, chunks: list[dict], mode: QueryMode) -> str:
        """Build a prompt with context blocks, truncating from least-relevant end.

        Each context block is labelled with its source file path and line range.
        If the assembled prompt would exceed *max_tokens* (estimated as len/4),
        chunks are removed from the **end** of the list (least relevant) until
        the prompt fits.
        """
        context_blocks: list[str] = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            file_path = meta.get("file_path", "unknown")
            start_line = meta.get("start_line", "?")
            end_line = meta.get("end_line", "?")
            content = chunk.get("content", "")
            block = (
                f"--- Source: {file_path} (lines {start_line}-{end_line}) ---\n"
                f"{content}\n"
            )
            context_blocks.append(block)

        # Assemble with truncation from the least-relevant end (last blocks)
        history_section = ""
        if hasattr(self, '_history') and self._history:
            history_lines = []
            for msg in self._history[-6:]:  # last 6 messages (3 exchanges)
                role = msg.role if hasattr(msg, 'role') else msg.get('role', '')
                content = msg.content if hasattr(msg, 'content') else msg.get('content', '')
                history_lines.append(f"{role.capitalize()}: {content}")
            history_section = "Conversation History:\n" + "\n".join(history_lines) + "\n\n"

        query_section = f"User Query:\n{query}\n"

        while context_blocks:
            context_text = "\n".join(context_blocks)
            full_prompt = f"{history_section}{context_text}\n{query_section}"
            estimated_tokens = len(full_prompt) / 4
            if estimated_tokens <= self.max_tokens:
                return full_prompt
            context_blocks.pop()

        return f"{history_section}{query_section}"

    # ------------------------------------------------------------------
    # Source reference helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_sources(chunks: list[dict]) -> list[dict]:
        """Convert retrieved chunks into serialisable source-reference dicts."""
        sources: list[dict] = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            sources.append({
                "file_path": meta.get("file_path", ""),
                "start_line": meta.get("start_line"),
                "end_line": meta.get("end_line"),
                "snippet": chunk.get("content", "")[:200],
            })
        return sources
