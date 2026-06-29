"""
Etapa 3: Reclassificação de Relevância (Reranking) com Cross-Encoder.
O modelo recebe pares (pergunta, trecho) e produz score de relevância mais preciso.
"""
from __future__ import annotations

from sentence_transformers import CrossEncoder

from src.extraction.chunker import Chunk


class CrossEncoderReranker:
    """Reclassifica chunks usando cross-encoder multilingual."""

    def __init__(self, model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"):
        print(f"Carregando cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name, max_length=512)
        self.model_name = model_name

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        """
        Reclassifica candidatos e retorna top_k mais relevantes.

        Args:
            query: Pergunta do usuário
            candidates: Lista de (Chunk, score_inicial) do FAISS
            top_k: Quantos chunks retornar após reranking

        Returns:
            Lista de (Chunk, score_reranking) ordenada por relevância decrescente
        """
        if not candidates:
            return []

        chunks = [c for c, _ in candidates]
        pairs = [(query, chunk.text) for chunk in chunks]

        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(chunks, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )

        return ranked[:top_k]
