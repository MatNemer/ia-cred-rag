"""
Pipeline de consulta: busca semântica -> reranking -> geração.
Etapas 2, 3 e 4 da metodologia.
Suporta Ollama (local), Groq e Google Gemini como provedores LLM.
"""
from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass

from config.settings import settings
from src.extraction.chunker import Chunk
from src.generation.base import BaseLLMProvider
from src.generation.llm_client import build_prompt, get_provider
from src.indexing.embedder import Embedder
from src.indexing.faiss_store import FAISSStore
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import SemanticRetriever


@dataclass
class QueryResult:
    """Resultado completo de uma consulta ao sistema RAG."""
    query: str
    answer: str
    retrieved_chunks: list[tuple[Chunk, float]]
    reranked_chunks: list[tuple[Chunk, float]]
    sources: list[dict]


class RAGPipeline:
    """Orquestra o pipeline completo de consulta RAG."""

    def __init__(
        self,
        corpus: list[Chunk],
        store: FAISSStore,
        embedder: Embedder,
        top_k_retrieve: int | None = None,
        top_k_rerank: int | None = None,
        rerank_model: str | None = None,
        # Seleção de provedor LLM
        llm_provider: str = "ollama",
        provider_kwargs: dict | None = None,
        # Parâmetros legados Ollama (mantidos para compatibilidade)
        ollama_base_url: str | None = None,
        llm_model: str | None = None,
        max_tokens: int | None = None,
    ):
        self.top_k_retrieve = top_k_retrieve or settings.top_k_retrieve
        self.top_k_rerank = top_k_rerank or settings.top_k_rerank

        self.retriever = SemanticRetriever(embedder, store, corpus)
        self.reranker = CrossEncoderReranker(model_name=rerank_model or settings.rerank_model)

        # Resolve kwargs do provedor (suporte a parâmetros legados do Ollama)
        kwargs = dict(provider_kwargs or {})
        if llm_provider == "ollama":
            if ollama_base_url:
                kwargs.setdefault("base_url", ollama_base_url)
            if llm_model:
                kwargs.setdefault("model", llm_model)
            if max_tokens:
                kwargs.setdefault("max_tokens", max_tokens)

        self._llm_provider_name = llm_provider
        self._provider_kwargs = kwargs
        self._provider: BaseLLMProvider | None = None

    def _get_provider(self) -> BaseLLMProvider:
        if self._provider is None:
            self._provider = get_provider(self._llm_provider_name, **self._provider_kwargs)
        return self._provider

    # ── Consulta individual ──────────────────────────────────────────────────

    def query(self, question: str) -> QueryResult:
        """Executa pipeline completo para uma pergunta (bloqueante)."""
        retrieved = self.retriever.retrieve(question, top_k=self.top_k_retrieve)
        reranked = self.reranker.rerank(question, retrieved, top_k=self.top_k_rerank)

        prompt = build_prompt(question, reranked)
        answer = self._get_provider().generate(prompt)

        sources = self._build_sources(reranked)
        return QueryResult(
            query=question,
            answer=answer,
            retrieved_chunks=retrieved,
            reranked_chunks=reranked,
            sources=sources,
        )

    def query_stream(self, question: str):
        """
        Versão com streaming para interface Streamlit.
        Yields: (event_type, data)
            event_type='chunk'   -> token parcial da resposta
            event_type='sources' -> lista de fontes (ao final)
        """
        retrieved = self.retriever.retrieve(question, top_k=self.top_k_retrieve)
        reranked = self.reranker.rerank(question, retrieved, top_k=self.top_k_rerank)

        prompt = build_prompt(question, reranked)
        for token in self._get_provider().generate_stream(prompt):
            yield "chunk", token

        yield "sources", self._build_sources(reranked)

    # ── Comparação entre provedores ──────────────────────────────────────────

    def query_compare(
        self,
        question: str,
        providers: list[BaseLLMProvider],
    ) -> tuple[dict[str, dict], list[dict]]:
        """
        Executa a mesma pergunta em múltiplos provedores LLM em paralelo.

        Retorna:
            results: dict label -> {"answer": str | None, "error": str | None}
            sources: lista de fontes (compartilhada, baseada no reranking)
        """
        retrieved = self.retriever.retrieve(question, top_k=self.top_k_retrieve)
        reranked = self.reranker.rerank(question, retrieved, top_k=self.top_k_rerank)
        prompt = build_prompt(question, reranked)

        def _call(provider: BaseLLMProvider) -> tuple[str, float]:
            t0 = time.perf_counter()
            answer = provider.generate(prompt)
            elapsed = time.perf_counter() - t0
            return answer, elapsed

        results: dict[str, dict] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(providers)) as executor:
            futures = {p.label: executor.submit(_call, p) for p in providers}
            for label, future in futures.items():
                try:
                    answer, elapsed = future.result(timeout=120)
                    results[label] = {"answer": answer, "elapsed": elapsed, "error": None}
                except Exception as exc:
                    results[label] = {"answer": None, "elapsed": None, "error": str(exc)}

        return results, self._build_sources(reranked)

    # ── Utilidades ───────────────────────────────────────────────────────────

    def _build_sources(self, reranked: list[tuple[Chunk, float]]) -> list[dict]:
        return [
            {
                "document": chunk.document_label,
                "page": chunk.page_number,
                "source_file": chunk.source_file,
                "score": round(score, 4),
                "text_preview": chunk.text[:300] + "..." if len(chunk.text) > 300 else chunk.text,
            }
            for chunk, score in reranked
        ]
