"""
Recuperação semântica: converte pergunta em embedding e busca no FAISS.
"""
from __future__ import annotations

from src.extraction.chunker import Chunk
from src.indexing.embedder import Embedder
from src.indexing.faiss_store import FAISSStore


class SemanticRetriever:
    """Busca semântica de chunks via FAISS."""

    def __init__(self, embedder: Embedder, store: FAISSStore, corpus: list[Chunk]):
        self.embedder = embedder
        self.store = store
        # Índice rápido chunk_id -> Chunk
        self._corpus_index: dict[int, Chunk] = {c.chunk_id: c for c in corpus}

    def retrieve(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        """Retorna top_k chunks mais similares à query com seus scores."""
        query_emb = self.embedder.embed_query(query)
        results = self.store.search(query_emb, top_k=top_k)

        chunks_with_scores: list[tuple[Chunk, float]] = []
        for chunk_id, score in results:
            if chunk_id in self._corpus_index:
                chunks_with_scores.append((self._corpus_index[chunk_id], score))

        return chunks_with_scores
