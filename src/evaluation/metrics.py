"""
Etapa 5: Métricas de Avaliação Experimental.
Implementa Precision@k, Recall@k, MRR e Completude.
"""
from __future__ import annotations

import numpy as np


def precision_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Fração dos top-k recuperados que são relevantes."""
    if k == 0:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Fração dos relevantes que foram recuperados no top-k."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids: list[int], relevant_ids: set[int]) -> float:
    """Posição recíproca média do primeiro resultado relevante."""
    for i, rid in enumerate(retrieved_ids, 1):
        if rid in relevant_ids:
            return 1.0 / i
    return 0.0


def f1_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """F1 combinando precision e recall no top-k."""
    p = precision_at_k(retrieved_ids, relevant_ids, k)
    r = recall_at_k(retrieved_ids, relevant_ids, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def compute_retrieval_metrics(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k_values: list[int] = [1, 3, 5, 10, 20],
) -> dict[str, float]:
    """Computa todas as métricas de recuperação para diferentes valores de k."""
    metrics: dict[str, float] = {}
    metrics["mrr"] = mean_reciprocal_rank(retrieved_ids, relevant_ids)

    for k in k_values:
        metrics[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"f1@{k}"] = f1_at_k(retrieved_ids, relevant_ids, k)

    return metrics


def average_metrics(all_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Calcula média de métricas sobre múltiplas queries."""
    if not all_metrics:
        return {}
    keys = all_metrics[0].keys()
    return {k: float(np.mean([m[k] for m in all_metrics])) for k in keys}


def check_faithfulness(answer: str, chunk_texts: list[str]) -> float:
    """
    Heurística simples de faithfulness: verifica se termos da resposta
    aparecem nos chunks fornecidos (proxy para groundedness).
    Retorna score 0.0-1.0.
    """
    if not answer or not chunk_texts:
        return 0.0

    context = " ".join(chunk_texts).lower()
    words = [w.lower() for w in answer.split() if len(w) > 4]

    if not words:
        return 0.0

    found = sum(1 for w in words if w in context)
    return found / len(words)
