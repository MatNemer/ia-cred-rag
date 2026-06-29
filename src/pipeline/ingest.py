"""
Pipeline de ingestão: extração -> chunking -> embedding -> indexação FAISS.
Etapas 1 e 2 da metodologia.
"""
from __future__ import annotations

from pathlib import Path

from config.settings import settings
from src.extraction.chunker import chunk_pages, load_corpus, save_corpus
from src.extraction.pdf_extractor import extract_all_pdfs
from src.indexing.embedder import Embedder
from src.indexing.faiss_store import FAISSStore


def run_ingest(
    raw_dir: Path | None = None,
    corpus_path: Path | None = None,
    faiss_index_path: Path | None = None,
    id_map_path: Path | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embed_model: str | None = None,
    embed_batch_size: int | None = None,
    force_rebuild: bool = False,
) -> tuple[list, FAISSStore, Embedder]:
    """
    Executa pipeline completo de ingestão.

    Returns:
        (corpus, faiss_store, embedder)
    """
    raw_dir = raw_dir or settings.raw_dir
    corpus_path = corpus_path or settings.corpus_path
    faiss_index_path = faiss_index_path or settings.faiss_index_path
    id_map_path = id_map_path or settings.id_map_path
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap
    embed_model = embed_model or settings.embed_model
    embed_batch_size = embed_batch_size or settings.embed_batch_size

    # --- Etapa 1: Construção e Preparação do Corpus ---
    if not force_rebuild and corpus_path.exists():
        print(f"Corpus já existe. Carregando de {corpus_path}")
        corpus = load_corpus(corpus_path)
    else:
        print("\n=== Etapa 1: Construção do Corpus Documental ===")
        pages = extract_all_pdfs(raw_dir)
        if not pages:
            raise RuntimeError(
                f"Nenhum conteúdo extraído. Adicione PDFs em: {raw_dir}"
            )
        corpus = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(f"Total de chunks gerados: {len(corpus)}")
        save_corpus(corpus, corpus_path)

    # --- Etapa 2: Indexação e Recuperação Semântica ---
    embedder = Embedder(model_name=embed_model)

    if not force_rebuild and faiss_index_path.exists() and id_map_path.exists():
        print(f"\nÍndice FAISS já existe. Carregando de {faiss_index_path}")
        store = FAISSStore.load(faiss_index_path, id_map_path)
    else:
        print("\n=== Etapa 2: Indexação e Recuperação Semântica ===")
        embeddings = embedder.embed_chunks(corpus, batch_size=embed_batch_size)
        chunk_ids = [c.chunk_id for c in corpus]

        store = FAISSStore(dimension=embedder.dimension)
        store.add(embeddings, chunk_ids)
        store.save(faiss_index_path, id_map_path)

    print(f"\nIngestão concluída: {store.total_vectors} vetores indexados.")
    return corpus, store, embedder
