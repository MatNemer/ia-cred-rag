"""
Script de Avaliação Experimental (Etapa 5) — provedor Ollama com método RAGAS.
Lê perguntas de benchmark_sem_chave (sem palavras-chave) e usa um LLM juiz
gratuito (Groq → Mistral → Ollama) para avaliar faithfulness, context
precision e context recall — método RAGAS sem dependência da biblioteca ragas.

Uso:
    python scripts/run_evaluation.py

Pré-requisitos:
    - Ollama rodando localmente com o modelo configurado
    - GROQ_API_KEY ou MISTRAL_API_KEY no .env (LLM juiz preferencial)
    - Índice FAISS construído: python scripts/build_index.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings
from src.evaluation.benchmark_sem_chave import get_all_questions, get_categories
from src.evaluation.metrics import average_metrics
from src.evaluation.ragas_judge import evaluate_sample
from src.evaluation.report import generate_metrics_plot, print_metrics_table, save_results_json
from src.generation.llm_client import get_provider
from src.pipeline.ingest import run_ingest
from src.pipeline.query import RAGPipeline


# ── Seleção do LLM juiz ───────────────────────────────────────────────────────

def _get_judge_provider():
    """Seleciona LLM juiz gratuito: Groq → Mistral → Ollama."""
    if settings.groq_api_key:
        print("LLM juiz: Groq")
        return get_provider("groq", temperature=0.0)
    if settings.mistral_api_key:
        print("LLM juiz: Mistral")
        return get_provider("mistral", temperature=0.0)
    print("LLM juiz: Ollama (local)")
    return get_provider("ollama", temperature=0.0)


# ── Pipeline principal ────────────────────────────────────────────────────────

def main():
    if not settings.faiss_index_path.exists():
        print("Indice FAISS nao encontrado. Execute primeiro:")
        print("   python scripts/build_index.py")
        sys.exit(1)

    print("=" * 60)
    print("AVALIACAO EXPERIMENTAL - Assistente de Credito Rural RAG")
    print("Provedor: Ollama | Metodo de avaliacao: RAGAS (LLM juiz)")
    print("=" * 60)

    corpus, store, embedder = run_ingest()
    pipeline = RAGPipeline(corpus=corpus, store=store, embedder=embedder)

    questions = get_all_questions()
    judge = _get_judge_provider()

    print(f"\nExecutando {len(questions)} perguntas de benchmark...")

    all_metrics: list[dict] = []
    detailed_results: list[dict] = []
    category_metrics: dict[str, list[dict]] = {cat: [] for cat in get_categories()}

    for q in questions:
        print(f"\n[{q.question_id}] {q.question[:60]}...")
        try:
            result = pipeline.query(q.question)
            contexts = [chunk.text for chunk, _ in result.reranked_chunks]

            metrics = evaluate_sample(
                question=q.question,
                answer=result.answer,
                contexts=contexts,
                ground_truth=q.reference_answer,
                provider=judge,
            )

            all_metrics.append(metrics)
            category_metrics[q.category].append(metrics)

            detailed_results.append({
                "question_id": q.question_id,
                "question":    q.question,
                "category":    q.category,
                "answer":      result.answer,
                "sources":     result.sources,
                "metrics":     metrics,
                "n_retrieved": len(result.retrieved_chunks),
                "n_reranked":  len(result.reranked_chunks),
            })

            print(
                f"  P@5={metrics['precision@5']:.3f} | "
                f"R@5={metrics['recall@5']:.3f} | "
                f"MRR={metrics['mrr']:.3f} | "
                f"Faith={metrics['faithfulness']:.3f}"
            )

        except Exception as e:
            print(f"  Erro: {e}")

    # ── Métricas globais ──────────────────────────────────────────────────────
    avg = average_metrics(all_metrics)
    print_metrics_table(avg)

    # ── Métricas por categoria ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("METRICAS POR CATEGORIA")
    print("=" * 60)
    avg_by_category: dict[str, dict] = {}
    for cat, metrics_list in category_metrics.items():
        if metrics_list:
            cat_avg = average_metrics(metrics_list)
            avg_by_category[cat] = {k: round(v, 4) for k, v in cat_avg.items()}
            print(f"\n[{cat}] ({len(metrics_list)} perguntas)")
            print(
                f"  P@5={cat_avg.get('precision@5', 0):.3f} | "
                f"R@5={cat_avg.get('recall@5', 0):.3f} | "
                f"F1@5={cat_avg.get('f1@5', 0):.3f} | "
                f"MRR={cat_avg.get('mrr', 0):.3f} | "
                f"Faith={cat_avg.get('faithfulness', 0):.3f}"
            )

    # ── Salva resultados ──────────────────────────────────────────────────────
    output_dir = Path("data/evaluation/ollama")
    output_dir.mkdir(parents=True, exist_ok=True)

    save_results_json(detailed_results, output_dir / "detailed_results.json")

    avg_path = output_dir / "avg_metrics.json"
    with open(avg_path, "w", encoding="utf-8") as f:
        json.dump({k: round(v, 4) for k, v in avg.items()}, f, indent=2)
    print(f"\nMetricas medias salvas em: {avg_path}")

    cat_path = output_dir / "avg_metrics_by_category.json"
    with open(cat_path, "w", encoding="utf-8") as f:
        json.dump(avg_by_category, f, ensure_ascii=False, indent=2)
    print(f"Metricas por categoria salvas em: {cat_path}")

    generate_metrics_plot(avg, output_dir / "metrics_plot.png", title_suffix=" — Ollama (RAGAS)")


if __name__ == "__main__":
    main()
