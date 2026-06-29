"""
Dataset de benchmark simplificado — sem palavras-chave.
Cada questão contém apenas o identificador, a pergunta, a categoria
e a resposta de referência (ground truth).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.evaluation.benchmark import BENCHMARK_QUESTIONS


@dataclass
class BenchmarkQuestionSimples:
    """Pergunta de benchmark sem palavras-chave."""
    question_id: str
    question: str
    category: str
    reference_answer: str


BENCHMARK_QUESTIONS_SIMPLES: list[BenchmarkQuestionSimples] = [
    BenchmarkQuestionSimples(
        question_id=q.question_id,
        question=q.question,
        category=q.category,
        reference_answer=q.reference_answer,
    )
    for q in BENCHMARK_QUESTIONS
]


def get_questions_by_category(category: str) -> list[BenchmarkQuestionSimples]:
    """Filtra perguntas por categoria."""
    return [q for q in BENCHMARK_QUESTIONS_SIMPLES if q.category == category]


def get_all_questions() -> list[BenchmarkQuestionSimples]:
    return BENCHMARK_QUESTIONS_SIMPLES


def get_categories() -> list[str]:
    """Retorna lista de categorias únicas."""
    return sorted(set(q.category for q in BENCHMARK_QUESTIONS_SIMPLES))
