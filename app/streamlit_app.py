"""
Interface interativa do Assistente de Crédito Rural.
Suporta 3 provedores LLM gratuitos para comparação de respostas:
  - Ollama  (local, sem API key)  https://ollama.com/download
  - Groq    (cloud, API key free) https://console.groq.com
  - Mistral (cloud, API key free) https://console.mistral.ai/api-keys
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
import streamlit as st

from config.settings import settings

ALL_PROVIDERS = ["Ollama", "Groq", "Mistral"]

# ─── Configuração da Página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="IA.CRED",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("IA.CRED")
st.caption("Um Assistente Virtual Baseado em RAG para Normas de Crédito Rural")

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configurações")

    # ── Modo de operação ──────────────────────────────────────────────────────
    modo = st.radio(
        "Modo de operação",
        ["Modelo único", "Comparar modelos"],
        help="No modo comparativo, a mesma pergunta é enviada aos modelos selecionados simultaneamente.",
    )
    compare_mode = modo == "Comparar modelos"

    # ── Seleção de modelo(s) ──────────────────────────────────────────────────
    if compare_mode:
        selected_models = st.multiselect(
            "Modelos a comparar",
            options=ALL_PROVIDERS,
            default=ALL_PROVIDERS,
            help="Selecione quais modelos participam da comparação.",
        )
        if not selected_models:
            st.warning("Selecione ao menos um modelo.")
        selected_single = None
    else:
        selected_single = st.selectbox(
            "Modelo ativo",
            options=ALL_PROVIDERS,
            index=0,
        )
        selected_models = []

    st.divider()

    # ── Ollama ────────────────────────────────────────────────────────────────
    st.subheader("Ollama (local)")
    ollama_ok = False
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
        models_available = [m["name"] for m in resp.json().get("models", [])]
        ollama_ok = True
        st.success("Ollama conectado")
    except Exception:
        models_available = []
        st.error(
            "Ollama nao encontrado\n\n"
            "1. Instale em: ollama.com/download\n"
            "2. Execute: `ollama pull llama3.2`"
        )

    if models_available:
        selected_ollama_model = st.selectbox(
            "Modelo Ollama",
            options=models_available,
            index=0,
        )
    else:
        selected_ollama_model = st.text_input(
            "Modelo Ollama",
            value=settings.llm_model,
            help="Ex: llama3.2, mistral, gemma2",
        )

    st.divider()

    # ── Groq ──────────────────────────────────────────────────────────────────
    st.subheader("Groq (cloud — gratuito)")
    st.caption("Chave em: console.groq.com")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=settings.groq_api_key,
        type="password",
        placeholder="gsk_...",
    )
    groq_model = st.selectbox(
        "Modelo Groq",
        options=["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "gemma2-9b-it", "llama-3.1-70b-versatile"],
        index=0,
    )

    st.divider()

    # ── Mistral ───────────────────────────────────────────────────────────────
    st.subheader("Mistral (cloud — gratuito)")
    st.caption("Chave em: console.mistral.ai/api-keys")
    mistral_api_key = st.text_input(
        "Mistral API Key",
        value=settings.mistral_api_key,
        type="password",
        placeholder="...",
    )
    mistral_model = st.selectbox(
        "Modelo Mistral",
        options=["mistral-small-latest", "open-mistral-nemo", "open-mistral-7b"],
        index=0,
    )

    st.divider()

    # ── Parâmetros de recuperação ─────────────────────────────────────────────
    st.subheader("Recuperacao RAG")
    top_k_retrieve = st.slider(
        "Chunks recuperados (FAISS)",
        min_value=5, max_value=50,
        value=settings.top_k_retrieve,
    )
    top_k_rerank = st.slider(
        "Chunks apos reranking",
        min_value=1, max_value=10,
        value=settings.top_k_rerank,
    )

    st.divider()

    # ── Índice ────────────────────────────────────────────────────────────────
    st.subheader("Indice RAG")
    if st.button("Reindexar Documentos", use_container_width=True):
        st.session_state["force_rebuild"] = True
        if "pipeline" in st.session_state:
            del st.session_state["pipeline"]
        st.cache_resource.clear()

    st.info(
        "Adicione PDFs em `data/raw/` e clique em Reindexar.\n\n"
        "Documentos suportados:\n"
        "- MCR (Manual de Credito Rural)\n"
        "- SCR (Sist. Informacoes de Credito)\n"
        "- IRPF (Instrucao Normativa RF)\n"
        "- CNA/SENAR (Cartilhas)"
    )

    st.divider()
    st.caption("TCC - CEFET-MG | Matheus Nemer Resende Temponi")


# ─── Carregamento do Pipeline ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="Carregando pipeline RAG...")
def load_pipeline(top_k_retrieve: int, top_k_rerank: int, force_rebuild: bool = False):
    from src.pipeline.ingest import run_ingest
    from src.pipeline.query import RAGPipeline

    corpus, store, embedder = run_ingest(force_rebuild=force_rebuild)
    pipeline = RAGPipeline(
        corpus=corpus,
        store=store,
        embedder=embedder,
        top_k_retrieve=top_k_retrieve,
        top_k_rerank=top_k_rerank,
    )
    return pipeline, len(corpus)


# ── Verificações de pré-requisitos ────────────────────────────────────────────
raw_dir = settings.raw_dir
has_docs = (raw_dir.exists() and list(raw_dir.glob("*.pdf"))) or settings.corpus_path.exists()

if not has_docs:
    st.warning("Nenhum documento encontrado. Adicione PDFs em `data/raw/` e recarregue.")
    st.stop()

force_rebuild = st.session_state.pop("force_rebuild", False)
try:
    pipeline, corpus_size = load_pipeline(top_k_retrieve, top_k_rerank, force_rebuild)
    with st.sidebar:
        st.success(f"Indice carregado — {corpus_size} chunks")
except Exception as e:
    st.error(f"Erro ao carregar pipeline: {e}")
    st.stop()


# ─── Funções auxiliares ───────────────────────────────────────────────────────
def _make_provider(name: str):
    """Instancia um provider pelo nome. Retorna a instância ou uma Exception."""
    from src.generation.ollama_provider import OllamaProvider
    from src.generation.groq_provider import GroqProvider
    from src.generation.mistral_provider import MistralProvider

    try:
        if name == "Ollama":
            if not ollama_ok:
                raise RuntimeError("Ollama nao esta rodando.")
            return OllamaProvider(
                base_url=settings.ollama_base_url,
                model=selected_ollama_model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
            )
        if name == "Groq":
            if not groq_api_key:
                raise ValueError("Informe a Groq API Key na barra lateral.")
            return GroqProvider(
                api_key=groq_api_key,
                model=groq_model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
            )
        if name == "Mistral":
            if not mistral_api_key:
                raise ValueError("Informe a Mistral API Key na barra lateral.")
            return MistralProvider(
                api_key=mistral_api_key,
                model=mistral_model,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
            )
    except Exception as exc:
        return exc


def _show_sources(sources: list[dict], expanded: bool = True):
    if not sources:
        return
    with st.expander("Fontes utilizadas", expanded=expanded):
        for i, source in enumerate(sources, 1):
            st.markdown(
                f"**[{i}]** {source['document']} — p. {source['page']} "
                f"*(relevancia: {source['score']:.3f})*"
            )
            st.caption(source["text_preview"])
            if i < len(sources):
                st.divider()


# ─── Histórico de Conversação ─────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("compare"):
            labels = list(msg["compare"].keys())
            cols = st.columns(len(labels))
            for col, label in zip(cols, labels):
                with col:
                    st.markdown(f"**{label}**")
                    answer = msg["compare"][label]
                    st.markdown(answer if answer else "*Sem resposta*")
                    elapsed = msg.get("elapsed", {}).get(label)
                    if elapsed is not None:
                        st.caption(f"⏱ {elapsed:.2f}s")
        else:
            st.markdown(msg["content"])
        if msg.get("sources"):
            _show_sources(msg["sources"], expanded=False)


# ─── Input do Usuário ─────────────────────────────────────────────────────────
if prompt := st.chat_input("Digite sua pergunta sobre credito rural..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # ── MODO COMPARAÇÃO ───────────────────────────────────────────────────────
    if compare_mode:
        if not selected_models:
            st.warning("Selecione ao menos um modelo na barra lateral.")
            st.stop()

        with st.chat_message("assistant"):
            cols = st.columns(len(selected_models))
            placeholders = {}

            # Instancia providers e monta colunas
            providers_map = {}
            for col, name in zip(cols, selected_models):
                with col:
                    st.markdown(f"**{name}**")
                    prov = _make_provider(name)
                    if isinstance(prov, Exception):
                        st.error(str(prov))
                        providers_map[name] = None
                    else:
                        providers_map[name] = prov
                        placeholders[name] = st.empty()

            active = [p for p in providers_map.values() if p is not None]

            results = {}
            sources = []
            if active:
                with st.spinner("Consultando modelos em paralelo..."):
                    try:
                        results, sources = pipeline.query_compare(prompt, active)
                    except Exception as e:
                        st.error(f"Erro na consulta: {e}")

            # Preenche placeholders com respostas e exibe tempo
            compare_map = {}
            for name in selected_models:
                prov = providers_map.get(name)
                if prov is None:
                    compare_map[name] = None
                    continue
                res = results.get(prov.label, {})
                if res.get("error"):
                    with cols[selected_models.index(name)]:
                        st.error(res["error"])
                    compare_map[name] = None
                else:
                    answer = res.get("answer", "")
                    elapsed = res.get("elapsed")
                    placeholders[name].markdown(answer)
                    if elapsed is not None:
                        with cols[selected_models.index(name)]:
                            st.caption(f"⏱ {elapsed:.2f}s")
                    compare_map[name] = answer

            _show_sources(sources, expanded=True)

        elapsed_map = {
            name: results.get(providers_map[name].label, {}).get("elapsed")
            for name in selected_models
            if providers_map.get(name) is not None
        }
        st.session_state.messages.append({
            "role": "assistant",
            "compare": compare_map,
            "elapsed": elapsed_map,
            "sources": sources,
        })

    # ── MODO ÚNICO ────────────────────────────────────────────────────────────
    else:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            sources = []

            provider = _make_provider(selected_single)
            if isinstance(provider, Exception):
                response_placeholder.error(str(provider))
            else:
                pipeline._provider = provider
                try:
                    for event_type, data in pipeline.query_stream(prompt):
                        if event_type == "chunk":
                            full_response += data
                            response_placeholder.markdown(full_response + "▌")
                        elif event_type == "sources":
                            sources = data
                    response_placeholder.markdown(full_response)
                except Exception as e:
                    full_response = f"Erro: {e}"
                    response_placeholder.error(full_response)

            _show_sources(sources, expanded=True)

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources,
        })


# ─── Perguntas de Exemplo ─────────────────────────────────────────────────────
if not st.session_state.messages:
    st.subheader("Exemplos de perguntas")
    example_questions = [
        "Quais sao as finalidades do credito rural?",
        "Quem pode ser beneficiario do credito rural?",
        "Como declarar dividas de credito rural no Imposto de Renda?",
        "O que e o PRONAF e quem tem direito?",
        "Quais garantias sao aceitas para credito rural?",
        "O que e o SCR e como consultar meu historico de credito?",
    ]

    cols = st.columns(2)
    for i, question in enumerate(example_questions):
        col = cols[i % 2]
        if col.button(f"💬 {question}", use_container_width=True, key=f"ex_{i}"):
            st.session_state.messages.append({"role": "user", "content": question})
            st.rerun()
