"""Vector store wrapper around ChromaDB for persistent chunk storage and retrieval."""

import chromadb

from app.models import Chunk


class VectorStore:
    """ChromaDB-backed vector store for document chunks and embeddings."""

    def __init__(self, persist_dir: str = "./chroma_data", collection_name: str = "codebase"):
        """Initialize ChromaDB with persistent storage."""
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Insert or update chunks with their embeddings and metadata."""
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.content for c in chunks],
            embeddings=embeddings,
            metadatas=[c.metadata for c in chunks],
        )

    def similarity_search(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where_filter: dict | None = None,
    ) -> list[dict]:
        """Find most similar chunks, optionally filtered by metadata.

        Returns list of dicts with keys: content, metadata, distance.
        Results ordered by descending similarity (ascending distance).
        """
        kwargs: dict = {"query_embeddings": [query_embedding], "n_results": n_results}
        if where_filter:
            kwargs["where"] = where_filter
        results = self._collection.query(**kwargs)

        items: list[dict] = []
        if results and results["documents"]:
            for i in range(len(results["documents"][0])):
                items.append({
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0.0,
                })
        return items

    def delete_collection(self) -> None:
        """Clear all data for re-ingestion."""
        self._client.delete_collection(name=self._collection_name)
        self._collection = self._client.get_or_create_collection(name=self._collection_name)

    def get_stats(self) -> dict:
        """Return collection statistics."""
        return {"count": self._collection.count()}
