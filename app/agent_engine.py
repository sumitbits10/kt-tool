"""Agentic RAG Engine — ReAct loop with tools for multi-step reasoning.

The agent can:
1. search_code("query") — semantic search across all chunks
2. search_by_type("java") — filter search by file type
3. search_class("ClassName") — targeted search for a specific class/method
4. final_answer("answer") — produce the final response

The LLM decides which tool to call at each step (max 5 steps).
"""

import logging
import re

from app.embeddings import EmbeddingService
from app.rag_engine import QueryMode, QueryResult, KT_SYSTEM_PROMPT, DEBUG_SYSTEM_PROMPT
from app.stack_trace import extract_stack_references
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)

MAX_STEPS = 5

TOOL_INSTRUCTIONS = """You have access to tools to explore a codebase and its documentation. Use them to gather information before answering.

Available tools (call EXACTLY one per response):
  TOOL: search_docs("your query about architecture, modules, or concepts")
  TOOL: search_code("your semantic search query for code")
  TOOL: search_by_type("file_type like java, xml, properties, markdown")
  TOOL: search_class("ClassName or methodName")
  TOOL: final_answer("Your complete, detailed answer here")

Rules:
- Call ONE tool per response, on its own line starting with TOOL:
- ALWAYS start by searching documentation first using search_docs — it contains architecture overviews, module guides, debugging guides, and onboarding docs
- Then use search_code or search_class to find specific code details
- Use search_by_type to find config files, docs, or specific languages
- When you have enough context from both docs and code, call final_answer
- You MUST eventually call final_answer
- Reference specific file paths and line numbers in your answer
- Combine insights from documentation AND code in your final answer
"""

AGENT_KT_SYSTEM = (
    "You are an expert codebase assistant. You help developers understand "
    "architecture, modules, data flows, and design decisions. "
    "Think step by step: FIRST search the documentation (markdown files) for high-level context, "
    "THEN search the code for specific implementation details, "
    "then provide a comprehensive answer combining both.\n\n" + TOOL_INSTRUCTIONS
)

AGENT_DEBUG_SYSTEM = (
    "You are an expert debugging assistant. You analyze stack traces and errors, "
    "identify root causes, and reference specific code locations. "
    "Think step by step: FIRST search the debugging guide documentation, "
    "THEN extract class/method names from the error and search for them in code, "
    "then provide root cause analysis with fixes.\n\n" + TOOL_INSTRUCTIONS
)

# Regex to parse tool calls from LLM output
_TOOL_RE = re.compile(
    r'TOOL:\s*(search_docs|search_code|search_by_type|search_class|final_answer)\s*\(\s*"((?:[^"\\]|\\.)*)"\s*\)',
    re.DOTALL,
)


class AgenticRAGEngine:
    """Agentic RAG engine with a ReAct reasoning loop."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        llm_client,
        max_tokens: int = 4096,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.max_tokens = max_tokens

    def query(self, user_query: str, mode: QueryMode, top_k: int = 5) -> QueryResult:
        """Run the agentic ReAct loop."""
        system_prompt = AGENT_KT_SYSTEM if mode == QueryMode.KT else AGENT_DEBUG_SYSTEM
        all_sources = []

        # Build initial message with the user's question
        conversation = f"User Question: {user_query}\n\n"
        conversation += "Think step by step. What do you need to search for first?\n"

        for step in range(MAX_STEPS):
            logger.info("Agent step %d/%d", step + 1, MAX_STEPS)

            # Ask the LLM what to do next
            prompt = self._truncate(conversation)
            llm_response = self.llm_client.generate(prompt, system_prompt=system_prompt)
            conversation += f"\nAssistant (Step {step + 1}):\n{llm_response}\n"

            # Parse tool call
            tool_match = _TOOL_RE.search(llm_response)
            if not tool_match:
                # No tool call found — check if the response looks like a final answer
                if step > 0 and len(llm_response) > 100:
                    logger.info("No tool call found but response is substantial, treating as answer")
                    return QueryResult(answer=llm_response, sources=all_sources, mode=mode)
                # Force a final answer on the last step
                if step == MAX_STEPS - 1:
                    conversation += "\nYou must now call final_answer with your response.\n"
                    continue
                conversation += "\nPlease call one of the available tools. Remember the format: TOOL: tool_name(\"argument\")\n"
                continue

            tool_name = tool_match.group(1)
            tool_arg = tool_match.group(2).replace('\\"', '"')

            logger.info("Agent calling tool: %s(%r)", tool_name, tool_arg[:80])

            # Execute the tool
            if tool_name == "final_answer":
                return QueryResult(answer=tool_arg, sources=all_sources, mode=mode)

            elif tool_name == "search_docs":
                results = self._search_docs(tool_arg, top_k)
                all_sources.extend(results["sources"])
                conversation += f"\nTool Result (search_docs):\n{results['text']}\n"

            elif tool_name == "search_code":
                results = self._search_code(tool_arg, top_k)
                all_sources.extend(results["sources"])
                conversation += f"\nTool Result (search_code):\n{results['text']}\n"

            elif tool_name == "search_by_type":
                results = self._search_by_type(tool_arg, top_k)
                all_sources.extend(results["sources"])
                conversation += f"\nTool Result (search_by_type):\n{results['text']}\n"

            elif tool_name == "search_class":
                results = self._search_class(tool_arg, top_k)
                all_sources.extend(results["sources"])
                conversation += f"\nTool Result (search_class):\n{results['text']}\n"

            conversation += "\nAnalyze the results. Do you need more information, or can you provide a final_answer?\n"

        # Fallback: force a final answer
        conversation += "\nYou've used all steps. Provide your final_answer now based on everything you've found.\n"
        prompt = self._truncate(conversation)
        final = self.llm_client.generate(prompt, system_prompt=system_prompt)

        # Try to extract final_answer tool call
        match = _TOOL_RE.search(final)
        if match and match.group(1) == "final_answer":
            return QueryResult(answer=match.group(2), sources=all_sources, mode=mode)

        return QueryResult(answer=final, sources=all_sources, mode=mode)

    def _search_docs(self, query: str, top_k: int) -> dict:
        """Search specifically in documentation files (markdown, text, pdf)."""
        embedding = self.embedding_service.embed_query(query)
        doc_types = ["markdown", "text", "pdf"]
        all_chunks = []
        for doc_type in doc_types:
            try:
                chunks = self.vector_store.similarity_search(
                    embedding, n_results=top_k, where_filter={"file_type": doc_type}
                )
                all_chunks.extend(chunks)
            except Exception:
                pass
        # Sort by relevance (lower distance = more relevant) and take top_k
        all_chunks.sort(key=lambda c: c.get("distance", 999))
        return self._format_results(all_chunks[:top_k])

    def _search_code(self, query: str, top_k: int) -> dict:
        """Semantic search across all chunks."""
        embedding = self.embedding_service.embed_query(query)
        chunks = self.vector_store.similarity_search(embedding, n_results=top_k)
        return self._format_results(chunks)

    def _search_by_type(self, file_type: str, top_k: int) -> dict:
        """Search filtered by file type."""
        # Use a generic query embedding since we're filtering by type
        embedding = self.embedding_service.embed_query(file_type)
        where_filter = {"file_type": file_type.strip().lower()}
        chunks = self.vector_store.similarity_search(embedding, n_results=top_k, where_filter=where_filter)
        return self._format_results(chunks)

    def _search_class(self, class_name: str, top_k: int) -> dict:
        """Search for a specific class or method name."""
        embedding = self.embedding_service.embed_query(class_name)
        chunks = self.vector_store.similarity_search(embedding, n_results=top_k * 2)
        # Re-rank: boost chunks that contain the class name
        name_lower = class_name.lower()
        boosted = [c for c in chunks if name_lower in c.get("content", "").lower()]
        rest = [c for c in chunks if name_lower not in c.get("content", "").lower()]
        chunks = (boosted + rest)[:top_k]
        return self._format_results(chunks)

    def _format_results(self, chunks: list[dict]) -> dict:
        """Format chunks into text for the conversation and source references."""
        if not chunks:
            return {"text": "No results found.", "sources": []}

        text_parts = []
        sources = []
        for i, chunk in enumerate(chunks):
            meta = chunk.get("metadata", {})
            fp = meta.get("file_path", "unknown")
            sl = meta.get("start_line", "?")
            el = meta.get("end_line", "?")
            content = chunk.get("content", "")
            text_parts.append(f"--- {fp} (lines {sl}-{el}) ---\n{content[:500]}")
            sources.append({
                "file_path": fp,
                "start_line": meta.get("start_line"),
                "end_line": meta.get("end_line"),
                "snippet": content[:200],
            })

        return {"text": "\n\n".join(text_parts), "sources": sources}

    def _truncate(self, text: str) -> str:
        """Truncate conversation to fit within token limit."""
        max_chars = self.max_tokens * 4
        if len(text) <= max_chars:
            return text
        # Keep the beginning (question) and end (recent context)
        keep_start = max_chars // 3
        keep_end = max_chars - keep_start - 50
        return text[:keep_start] + "\n...[earlier context truncated]...\n" + text[-keep_end:]
