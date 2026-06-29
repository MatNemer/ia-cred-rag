"""
Geração de relatórios e gráficos de avaliação experimental.
"""
from __future__ import annotations

import json
from pathlib import Path


def save_results_json(results: list[dict], output_path: Path) -> None:
    """Salva resultados detalhados em JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Resultados salvos em: {output_path}")


def print_metrics_table(avg_metrics: dict[str, float]) -> None:
    """Exibe tabela de métricas no terminal."""
    print("\n" + "=" * 50)
    print("RESULTADOS DA AVALIAÇÃO EXPERIMENTAL")
    print("=" * 50)
    print(f"{'Métrica':<25} {'Valor':>10}")
    print("-" * 35)
    for metric, value in sorted(avg_metrics.items()):
        print(f"{metric:<25} {value:>10.4f}")
    print("=" * 50)


def generate_metrics_plot(
    avg_metrics: dict[str, float],
    output_path: Path,
    title_suffix: str = "",
) -> None:
    """Gera gráfico de barras das métricas de recuperação."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        k_values = [1, 3, 5, 10, 20]
        precisions = [avg_metrics.get(f"precision@{k}", 0) for k in k_values]
        recalls = [avg_metrics.get(f"recall@{k}", 0) for k in k_values]
        f1s = [avg_metrics.get(f"f1@{k}", 0) for k in k_values]

        x = range(len(k_values))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar([i - width for i in x], precisions, width, label="Precision@k", color="#2196F3")
        bars2 = ax.bar(x, recalls, width, label="Recall@k", color="#4CAF50")
        bars3 = ax.bar([i + width for i in x], f1s, width, label="F1@k", color="#FF9800")

        ax.set_xlabel("k")
        ax.set_ylabel("Score")
        ax.set_title(f"Métricas de Recuperação do Sistema RAG\nAssistente de Crédito Rural{title_suffix}")
        ax.set_xticks(x)
        ax.set_xticklabels([f"k={k}" for k in k_values])
        ax.set_ylim(0, 1.1)

        for bar in bars1 + bars2 + bars3:
            height = bar.get_height()
            if height > 0:
                ax.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=7,
                )

        mrr = avg_metrics.get("mrr", 0)
        ax.axhline(y=mrr, color="red", linestyle="--", linewidth=1.5, label=f"MRR = {mrr:.4f}")
        ax.legend()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Gráfico salvo em: {output_path}")

    except ImportError:
        print("matplotlib não disponível. Pulando geração de gráfico.")


def generate_comparison_plot(
    all_metrics: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    """Gera gráfico comparativo de métricas-chave entre provedores LLM."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import numpy as np

        matplotlib.use("Agg")

        key_metrics = ["precision@5", "recall@5", "f1@5", "mrr", "faithfulness"]
        labels = list(all_metrics.keys())
        n_metrics = len(key_metrics)
        n_providers = len(labels)

        x = np.arange(n_metrics)
        width = 0.8 / n_providers
        colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, (label, metrics) in enumerate(all_metrics.items()):
            values = [metrics.get(m, 0) for m in key_metrics]
            offset = (i - (n_providers - 1) / 2) * width
            bars = ax.bar(x + offset, values, width, label=label, color=colors[i % len(colors)])

            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.annotate(
                        f"{height:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=7,
                    )

        ax.set_xlabel("Métrica")
        ax.set_ylabel("Score")
        ax.set_title("Comparação de Provedores LLM\nAssistente de Crédito Rural — RAG")
        ax.set_xticks(x)
        ax.set_xticklabels(key_metrics, rotation=15, ha="right")
        ax.set_ylim(0, 1.15)
        ax.legend()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Gráfico comparativo salvo em: {output_path}")

    except ImportError:
        print("matplotlib não disponível. Pulando geração de gráfico comparativo.")
