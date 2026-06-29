from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Ollama (LLM local, gratuito) ─────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2"
    llm_max_tokens: int = 1500
    llm_temperature: float = 0.1

    # ── Groq (cloud, gratuito com API key — https://console.groq.com) ────────
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"

    # ── Mistral AI (cloud, gratuito com API key — https://console.mistral.ai) ──
    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-latest"

    # ── Embedding ─────────────────────────────────────────────────────────────
    embed_model: str = "paraphrase-multilingual-mpnet-base-v2"
    embed_batch_size: int = 32

    # ── Reranking ─────────────────────────────────────────────────────────────
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    top_k_retrieve: int = 20
    top_k_rerank: int = 5

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Paths ─────────────────────────────────────────────────────────────────
    raw_dir: Path = BASE_DIR / "data" / "raw"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    index_dir: Path = BASE_DIR / "data" / "index"
    corpus_path: Path = BASE_DIR / "data" / "processed" / "corpus.json"
    faiss_index_path: Path = BASE_DIR / "data" / "index" / "faiss.index"
    id_map_path: Path = BASE_DIR / "data" / "index" / "id_map.json"


settings = Settings()
