import numpy as np
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────────────────────
# Dados (mesmos valores da Figura 3 do trabalho)
# Métricas comparadas entre os três provedores de LLM
# ──────────────────────────────────────────────────────────────
metricas = ["precision@5", "recall@5", "f1@5", "mrr", "faithfulness"]

ollama  = [0.53, 0.52, 0.46, 0.72, 0.49]
groq    = [0.56, 0.52, 0.47, 0.75, 0.40]
mistral = [0.53, 0.52, 0.46, 0.72, 0.30]

# Cores idênticas às do gráfico original
COR_OLLAMA  = "#1f9be0"  # azul
COR_GROQ    = "#43a047"  # verde
COR_MISTRAL = "#f5a623"  # laranja

# ──────────────────────────────────────────────────────────────
# Tamanhos de fonte (os "circulados" foram aumentados)
# ──────────────────────────────────────────────────────────────
FONTE_VALOR    = 12   # rótulos de valor sobre as barras  (circulado)
FONTE_XTICK    = 13   # rótulos das métricas no eixo x     (circulado)
FONTE_YTICK    = 11
FONTE_EIXO     = 13
FONTE_LEGENDA  = 11

x = np.arange(len(metricas))
largura = 0.27

fig, ax = plt.subplots(figsize=(10, 5.5))

b1 = ax.bar(x - largura, ollama,  largura, label="Ollama",  color=COR_OLLAMA)
b2 = ax.bar(x,           groq,    largura, label="Groq",    color=COR_GROQ)
b3 = ax.bar(x + largura, mistral, largura, label="Mistral", color=COR_MISTRAL)

# Rótulos de valor sobre cada barra (fonte aumentada)
for barras in (b1, b2, b3):
    for b in barras:
        altura = b.get_height()
        ax.annotate(f"{altura:.2f}",
                    xy=(b.get_x() + b.get_width() / 2, altura),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=FONTE_VALOR)

# Eixos
ax.set_xlabel("Métrica", fontsize=FONTE_EIXO)
ax.set_ylabel("Score", fontsize=FONTE_EIXO)
ax.set_xticks(x)
ax.set_xticklabels(metricas, fontsize=FONTE_XTICK)   # rótulos circulados, fonte maior
ax.tick_params(axis="y", labelsize=FONTE_YTICK)
ax.set_ylim(0, 1.1)

# ──────────────────────────────────────────────────────────────
# Correções: remover título interno e bordas superior e direita
# ──────────────────────────────────────────────────────────────
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(loc="upper right", frameon=True, fontsize=FONTE_LEGENDA)

plt.tight_layout()
plt.savefig("figura3_provedores.png", dpi=300, bbox_inches="tight")
plt.savefig("figura3_provedores.pdf", bbox_inches="tight")
print("Gráfico salvo: figura3_provedores.png e figura3_provedores.pdf")