"""
Avaliação com LLM juiz — método RAGAS (implementação customizada).

Não depende da biblioteca ragas; usa os provedores LLM já integrados no projeto
(Groq, Mistral ou Ollama). Implementa as três métricas centrais do método RAGAS:

  faithfulness:      a resposta se apoia apenas no contexto recuperado?
  context_precision: os contextos recuperados são relevantes para a pergunta?
  context_recall:    os contextos cobrem a resposta de referência (ground truth)?

Referência metodológica:
  Es, S. et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation.
  arXiv:2309.15217. https://arxiv.org/abs/2309.15217
"""
from __future__ import annotations

import re

from src.generation.base import BaseLLMProvider


# ── Utilitário de parsing ─────────────────────────────────────────────────────

def _parse_score(text: str) -> float:
    """Extrai o primeiro float de 0-1 da resposta do LLM juiz."""
    matches = re.findall(r'\b(1(?:\.0+)?|0(?:\.\d+)?)\b', text)
    if matches:
        return min(1.0, max(0.0, float(matches[-1])))
    return 0.0


# ── Métricas individuais ──────────────────────────────────────────────────────

def judge_faithfulness(
    question: str,
    answer: str,
    contexts: list[str],
    provider: BaseLLMProvider,
) -> float:
    """
    Fidelidade: proporção das afirmações da resposta verificáveis no contexto.
    Score 0.0 (nenhuma verificável) a 1.0 (todas verificáveis).
    """
    if not answer or not contexts:
        return 0.0

    context_block = "\n---\n".join(
        f"Contexto {i + 1}: {c[:600]}" for i, c in enumerate(contexts)
    )
    prompt = (
        "Você é um avaliador imparcial de sistemas de busca e geração de texto.\n\n"
        f"PERGUNTA: {question}\n\n"
        f"CONTEXTOS RECUPERADOS:\n{context_block}\n\n"
        f"RESPOSTA DO SISTEMA:\n{answer}\n\n"
        "Tarefa: estime a proporção das afirmações factuais da RESPOSTA que podem "
        "ser verificadas diretamente nos CONTEXTOS acima.\n"
        "- 0.0 = nenhuma afirmação é verificável no contexto (possível alucinação total)\n"
        "- 1.0 = todas as afirmações são verificáveis no contexto\n\n"
        "Responda SOMENTE com um número entre 0.0 e 1.0, sem explicações:"
    )
    result = provider.generate(prompt)
    return _parse_score(result)


def judge_context_precision(
    question: str,
    contexts: list[str],
    ground_truth: str,
    provider: BaseLLMProvider,
) -> float:
    """
    Precisão do contexto: proporção dos contextos recuperados que são relevantes
    para responder à pergunta, considerando a resposta de referência.
    Score 0.0 (nenhum relevante) a 1.0 (todos relevantes).
    """
    if not contexts:
        return 0.0

    context_block = "\n---\n".join(
        f"Contexto {i + 1}: {c[:500]}" for i, c in enumerate(contexts)
    )
    prompt = (
        "Você é um avaliador imparcial de sistemas de recuperação de informação.\n\n"
        f"PERGUNTA: {question}\n\n"
        f"RESPOSTA DE REFERÊNCIA (ground truth): {ground_truth[:400]}\n\n"
        f"CONTEXTOS RECUPERADOS PELO SISTEMA:\n{context_block}\n\n"
        "Tarefa: estime a proporção dos CONTEXTOS acima que são genuinamente "
        "relevantes para responder à pergunta (considerando o que a resposta de "
        "referência espera).\n"
        "- 0.0 = nenhum contexto é relevante\n"
        "- 1.0 = todos os contextos são relevantes\n\n"
        "Responda SOMENTE com um número entre 0.0 e 1.0, sem explicações:"
    )
    result = provider.generate(prompt)
    return _parse_score(result)


def judge_context_recall(
    contexts: list[str],
    ground_truth: str,
    provider: BaseLLMProvider,
) -> float:
    """
    Cobertura do contexto: proporção das informações da resposta de referência
    que estão presentes nos contextos recuperados.
    Score 0.0 (nada coberto) a 1.0 (tudo coberto).
    """
    if not contexts or not ground_truth:
        return 0.0

    context_block = "\n---\n".join(
        f"Contexto {i + 1}: {c[:500]}" for i, c in enumerate(contexts)
    )
    prompt = (
        "Você é um avaliador imparcial de sistemas de recuperação de informação.\n\n"
        f"RESPOSTA DE REFERÊNCIA (ground truth):\n{ground_truth}\n\n"
        f"CONTEXTOS RECUPERADOS PELO SISTEMA:\n{context_block}\n\n"
        "Tarefa: estime a proporção das informações presentes na RESPOSTA DE "
        "REFERÊNCIA que podem ser encontradas nos CONTEXTOS acima.\n"
        "- 0.0 = nenhuma informação da referência está nos contextos\n"
        "- 1.0 = todas as informações da referência estão nos contextos\n\n"
        "Responda SOMENTE com um número entre 0.0 e 1.0, sem explicações:"
    )
    result = provider.generate(prompt)
    return _parse_score(result)


# ── Avaliação de uma amostra completa ────────────────────────────────────────

def evaluate_sample(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    provider: BaseLLMProvider,
) -> dict[str, float]:
    """
    Avalia uma amostra completa com as três métricas RAGAS usando o LLM juiz.
    Retorna dicionário com as métricas no mesmo formato do restante do pipeline.
    MRR é aproximado por context_precision (Average Precision é proxy de MRR
    para listas ranqueadas sem ground-truth por posição).
    """
    f = judge_faithfulness(question, answer, contexts, provider)
    p = judge_context_precision(question, contexts, ground_truth, provider)
    r = judge_context_recall(contexts, ground_truth, provider)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    return {
        "precision@5":  round(p, 4),
        "recall@5":     round(r, 4),
        "f1@5":         round(f1, 4),
        "mrr":          round(p, 4),
        "faithfulness": round(f, 4),
    }
