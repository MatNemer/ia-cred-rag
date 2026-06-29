"""
Script de Avaliação Experimental — Todos os Provedores (Etapa 5).
Executa o benchmark para Ollama, Groq e Mistral e gera gráficos por modelo
e um gráfico comparativo final.

Uso:
    python scripts/run_evaluation_all.py

Pré-requisitos:
    - Ollama rodando localmente com o modelo configurado
    - GROQ_API_KEY e MISTRAL_API_KEY definidas no .env (provedores sem chave são pulados)
    - Índice FAISS construído: python scripts/build_index.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings
from src.evaluation.benchmark import get_all_questions, get_categories
from src.evaluation.metrics import average_metrics, check_faithfulness, compute_retrieval_metrics
from src.evaluation.report import (
    generate_comparison_plot,
    generate_metrics_plot,
    print_metrics_table,
    save_results_json,
)
from src.generation.llm_client import get_provider
from src.pipeline.ingest import run_ingest
from src.pipeline.query import RAGPipeline

PROVIDERS = [
    {
        "name": "ollama",
        "label": "Ollama",
        "kwargs": {},
    },
    {
        "name": "groq",
        "label": "Groq",
        "kwargs": {"api_key": settings.groq_api_key, "model": settings.groq_model},
    },
    {
        "name": "mistral",
        "label": "Mistral",
        "kwargs": {"api_key": settings.mistral_api_key, "model": settings.mistral_model},
    },
]


def _run_benchmark(pipeline: RAGPipeline) -> tuple[list[dict], dict, dict[str, dict], float]:
    questions = get_all_questions()
    all_metrics: list[dict] = []
    detailed_results: list[dict] = []
    category_metrics: dict[str, list[dict]] = {cat: [] for cat in get_categories()}
    elapsed_times: list[float] = []

    for q in questions:
        print(f"\n[{q.question_id}] {q.question[:60]}...")
        try:
            t0 = time.perf_counter()
            result = pipeline.query(q.question)
            elapsed = time.perf_counter() - t0
            elapsed_times.append(elapsed)

            retrieved_ids = [chunk.chunk_id for chunk, _ in result.retrieved_chunks]
            reranked_ids = [chunk.chunk_id for chunk, _ in result.reranked_chunks]
            reranked_texts = [chunk.text for chunk, _ in result.reranked_chunks]

            relevant_ids = set()
            for keyword in q.keywords:
                for chunk, _ in result.retrieved_chunks:
                    if keyword.lower() in chunk.text.lower():
                        relevant_ids.add(chunk.chunk_id)

            metrics = compute_retrieval_metrics(reranked_ids + retrieved_ids, relevant_ids)
            metrics["faithfulness"] = check_faithfulness(result.answer, reranked_texts)
            all_metrics.append(metrics)
            category_metrics[q.category].append(metrics)

            detailed_results.append({
                "question_id": q.question_id,
                "question": q.question,
                "category": q.category,
                "answer": result.answer,
                "sources": result.sources,
                "metrics": {k: round(v, 4) for k, v in metrics.items()},
                "elapsed_s": round(elapsed, 3),
                "n_retrieved": len(result.retrieved_chunks),
                "n_reranked": len(result.reranked_chunks),
            })

            print(
                f"  P@5={metrics.get('precision@5', 0):.3f} | "
                f"R@5={metrics.get('recall@5', 0):.3f} | "
                f"MRR={metrics.get('mrr', 0):.3f} | "
                f"Faith={metrics.get('faithfulness', 0):.3f} | "
                f"t={elapsed:.2f}s"
            )

        except Exception as e:
            print(f"  Erro: {e}")

    avg_by_category = {
        cat: {k: round(v, 4) for k, v in average_metrics(m).items()}
        for cat, m in category_metrics.items()
        if m
    }
    mean_elapsed = round(sum(elapsed_times) / len(elapsed_times), 3) if elapsed_times else 0.0
    return detailed_results, average_metrics(all_metrics), avg_by_category, mean_elapsed


def main():
    if not settings.faiss_index_path.exists():
        print("Indice FAISS nao encontrado. Execute primeiro:")
        print("   python scripts/build_index.py")
        sys.exit(1)

    print("=" * 60)
    print("AVALIACAO EXPERIMENTAL — TODOS OS PROVEDORES")
    print("Assistente de Credito Rural RAG")
    print("=" * 60)

    corpus, store, embedder = run_ingest()

    all_avg_metrics: dict[str, dict] = {}
    all_response_times: dict[str, float] = {}

    for prov_cfg in PROVIDERS:
        name = prov_cfg["name"]
        label = prov_cfg["label"]

        if name == "groq" and not settings.groq_api_key:
            print(f"\nGroq API key nao configurada. Pulando {label}.")
            continue
        if name == "mistral" and not settings.mistral_api_key:
            print(f"\nMistral API key nao configurada. Pulando {label}.")
            continue

        print(f"\n{'=' * 60}")
        print(f"Provedor: {label}")
        print("=" * 60)

        try:
            provider = get_provider(name, **prov_cfg["kwargs"])
            pipeline = RAGPipeline(corpus=corpus, store=store, embedder=embedder)
            pipeline._provider = provider

            detailed_results, avg, avg_by_category, mean_elapsed = _run_benchmark(pipeline)
            all_response_times[label] = mean_elapsed
            print(f"Tempo medio de resposta: {mean_elapsed:.2f}s")

            output_dir = Path("data/evaluation") / name
            output_dir.mkdir(parents=True, exist_ok=True)

            save_results_json(detailed_results, output_dir / "detailed_results.json")

            avg_path = output_dir / "avg_metrics.json"
            with open(avg_path, "w", encoding="utf-8") as f:
                json.dump({k: round(v, 4) for k, v in avg.items()}, f, indent=2)
            print(f"Metricas medias salvas em: {avg_path}")

            cat_path = output_dir / "avg_metrics_by_category.json"
            with open(cat_path, "w", encoding="utf-8") as f:
                json.dump(avg_by_category, f, ensure_ascii=False, indent=2)
            print(f"Metricas por categoria salvas em: {cat_path}")

            print_metrics_table(avg)
            generate_metrics_plot(avg, output_dir / "metrics_plot.png", title_suffix=f" — {label}")

            all_avg_metrics[label] = avg

        except Exception as e:
            print(f"Erro ao avaliar {label}: {e}")

    if len(all_avg_metrics) > 1:
        generate_comparison_plot(all_avg_metrics, Path("data/evaluation/comparison_plot.png"))
    elif len(all_avg_metrics) == 1:
        print("\nApenas um provedor avaliado — grafico comparativo nao gerado.")

    if all_response_times:
        print("\n" + "=" * 60)
        print("TEMPO MEDIO DE RESPOSTA POR PROVEDOR")
        print("=" * 60)
        for label, t in all_response_times.items():
            print(f"  {label:<10}: {t:.2f}s")

        time_path = Path("data/evaluation/response_times.json")
        with open(time_path, "w", encoding="utf-8") as f:
            json.dump(all_response_times, f, indent=2)
        print(f"\nTempos salvos em: {time_path}")


if __name__ == "__main__":
    main()
