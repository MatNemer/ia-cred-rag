"""
Etapa 4: Geração de Respostas Fundamentadas.
Suporta múltiplos provedores: Ollama (local), Groq (cloud) e Google Gemini (cloud).

Provedores gratuitos:
  - Ollama: local, sem API key. https://ollama.com/download
  - Groq:   cloud, API key gratuita. https://console.groq.com
  - Gemini: cloud, API key gratuita. https://aistudio.google.com/app/apikey
"""
from __future__ import annotations

from src.extraction.chunker import Chunk
from src.generation.base import BaseLLMProvider

SYSTEM_PROMPT = """Você é um assistente especializado em crédito rural brasileiro.

Suas regras:
1. Responda APENAS com base nos trechos de documentos oficiais fornecidos abaixo.
2. Cite sempre a fonte de cada informação no formato [Fonte: nome_do_documento, p.número].
3. Use linguagem clara e objetiva para produtores rurais e analistas.
4. Se a informação NÃO estiver nos trechos fornecidos, diga: "Não encontrei essa informação nos documentos disponíveis."
5. NUNCA invente ou extrapole informações além do que está escrito nos trechos.
"""


def build_context_block(reranked_chunks: list[tuple[Chunk, float]]) -> str:
    """Formata os chunks como bloco de contexto para o LLM."""
    blocks = []
    for i, (chunk, score) in enumerate(reranked_chunks, 1):
        block = (
            f"[Trecho {i}]\n"
            f"Fonte: {chunk.document_label}\n"
            f"Página: {chunk.page_number}\n"
            f"---\n"
            f"{chunk.text}"
        )
        blocks.append(block)
    return "\n\n".join(blocks)


def build_prompt(query: str, reranked_chunks: list[tuple[Chunk, float]]) -> str:
    """Monta o prompt completo (sistema + contexto + pergunta)."""
    context = build_context_block(reranked_chunks)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"DOCUMENTOS OFICIAIS:\n{context}\n\n"
        f"PERGUNTA: {query}\n\n"
        f"RESPOSTA (cite as fontes no formato [Fonte: documento, p.X]):"
    )


# Alias interno para compatibilidade com código legado
_build_prompt = build_prompt


def get_provider(
    provider: str = "ollama",
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_tokens: int = 1500,
    temperature: float = 0.1,
) -> BaseLLMProvider:
    """Factory de provedores LLM."""
    from config.settings import settings

    if provider == "ollama":
        from src.generation.ollama_provider import OllamaProvider
        return OllamaProvider(
            base_url=base_url or settings.ollama_base_url,
            model=model or settings.llm_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    if provider == "groq":
        from src.generation.groq_provider import GroqProvider
        return GroqProvider(
            api_key=api_key or settings.groq_api_key,
            model=model or settings.groq_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    if provider == "mistral":
        from src.generation.mistral_provider import MistralProvider
        return MistralProvider(
            api_key=api_key or settings.mistral_api_key,
            model=model or settings.mistral_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    raise ValueError(f"Provider desconhecido: '{provider}'. Use: ollama, groq ou mistral.")


# ── Funções legadas (mantidas para compatibilidade) ──────────────────────────

def _check_ollama(base_url: str) -> None:
    import httpx
    try:
        httpx.get(f"{base_url}/api/tags", timeout=3)
    except Exception:
        raise RuntimeError(
            "Ollama nao esta rodando.\n"
            "Instale em: https://ollama.com/download\n"
            "Apos instalar, execute: ollama pull llama3.2\n"
            "O Ollama inicia automaticamente com o Windows."
        )


def generate_answer(
    query: str,
    reranked_chunks: list[tuple[Chunk, float]],
    base_url: str = "http://localhost:11434",
    model: str = "llama3.2",
    max_tokens: int = 1500,
    temperature: float = 0.1,
) -> str:
    provider = get_provider("ollama", base_url=base_url, model=model,
                            max_tokens=max_tokens, temperature=temperature)
    return provider.generate(build_prompt(query, reranked_chunks))


def generate_answer_stream(
    query: str,
    reranked_chunks: list[tuple[Chunk, float]],
    base_url: str = "http://localhost:11434",
    model: str = "llama3.2",
    max_tokens: int = 1500,
    temperature: float = 0.1,
):
    provider = get_provider("ollama", base_url=base_url, model=model,
                            max_tokens=max_tokens, temperature=temperature)
    yield from provider.generate_stream(build_prompt(query, reranked_chunks))
