"""Embedding service for the KT & Debug Assistant.

Uses sentence-transformers to generate vector embeddings locally.
No external API calls — the model runs entirely on the host machine.
"""

from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Generates vector embeddings using a local sentence-transformers model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Load the sentence-transformers model at init.

        Args:
            model_name: HuggingFace model identifier. Defaults to all-MiniLM-L6-v2.
        """
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed a list of text strings.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (one per input text).
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string.

        Args:
            query: The query text to embed.

        Returns:
            A single embedding vector.
        """
        embedding = self.model.encode([query], convert_to_numpy=True)
        return embedding[0].tolist()
