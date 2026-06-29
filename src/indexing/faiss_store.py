"""
Etapa 2b: Construção e persistência do índice FAISS.
Usa IndexIDMap2 + IndexFlatIP para cosine similarity com chunk_ids externos.
"""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from src.extraction.chunker import Chunk


class FAISSStore:
    """Índice vetorial FAISS com mapeamento de IDs externos."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        base_index = faiss.IndexFlatIP(dimension)  # inner product = cosine em vetores normalizados
        self.index = faiss.IndexIDMap2(base_index)
        self._id_map: dict[int, int] = {}  # chunk_id -> posição no corpus

    def add(self, embeddings: np.ndarray, chunk_ids: list[int]) -> None:
        """Adiciona embeddings ao índice."""
        ids_array = np.array(chunk_ids, dtype=np.int64)
        faiss.normalize_L2(embeddings)
        self.index.add_with_ids(embeddings, ids_array)
        for pos, cid in enumerate(chunk_ids):
            self._id_map[cid] = pos

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        """Retorna lista de (chunk_id, score) para a query."""
        q = query_embedding.copy()
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, top_k)
        results = [
            (int(cid), float(score))
            for cid, score in zip(ids[0], scores[0])
            if cid != -1  # -1 indica slot vazio
        ]
        return results

    def save(self, index_path: Path, id_map_path: Path) -> None:
        """Persiste índice e mapa de IDs em disco.
        Usa serialize_index (bytes) para contornar limitação do FAISS
        com caminhos contendo caracteres não-ASCII no Windows.
        """
        index_path.parent.mkdir(parents=True, exist_ok=True)
        data = faiss.serialize_index(self.index)
        with open(index_path, "wb") as f:
            f.write(data.tobytes())
        with open(id_map_path, "w", encoding="utf-8") as f:
            json.dump(self._id_map, f)
        print(f"Índice FAISS salvo: {self.index.ntotal} vetores -> {index_path}")

    @classmethod
    def load(cls, index_path: Path, id_map_path: Path) -> "FAISSStore":
        """Carrega índice e mapa de IDs do disco."""
        with open(index_path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        index = faiss.deserialize_index(data)
        with open(id_map_path, "r", encoding="utf-8") as f:
            id_map = {int(k): v for k, v in json.load(f).items()}

        # Descobrir dimensão do índice carregado
        dimension = index.d
        store = cls.__new__(cls)
        store.dimension = dimension
        store.index = index
        store._id_map = id_map
        return store

    @property
    def total_vectors(self) -> int:
        return self.index.ntotal
