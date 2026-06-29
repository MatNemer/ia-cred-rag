"""
Etapa 2a: Geração de embeddings vetoriais com modelo multilingual.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.extraction.chunker import Chunk


class Embedder:
    """Gera embeddings para chunks usando sentence-transformers."""

    def __init__(self, model_name: str = "paraphrase-multilingual-mpnet-base-v2"):
        print(f"Carregando modelo de embedding: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def embed_chunks(self, chunks: list[Chunk], batch_size: int = 32) -> np.ndarray:
        """Gera embeddings para uma lista de chunks."""
        texts = [c.text for c in chunks]
        print(f"Gerando embeddings para {len(texts)} chunks...")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # normaliza L2 para cosine similarity
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Gera embedding para uma pergunta."""
        embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embedding.astype(np.float32)

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()
