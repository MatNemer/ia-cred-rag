"""
Script CLI para construção do índice RAG.
Executa as Etapas 1 e 2 da metodologia.

Uso:
    python scripts/build_index.py
    python scripts/build_index.py --force-rebuild
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Adiciona raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings
from src.pipeline.ingest import run_ingest


def main():
    parser = argparse.ArgumentParser(
        description="Constrói o índice FAISS para o Assistente de Crédito Rural"
    )
    parser.add_argument(
        "--force-rebuild", action="store_true",
        help="Força reconstrução mesmo se índice já existir"
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=settings.raw_dir,
        help=f"Diretório com PDFs (padrão: {settings.raw_dir})"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("ASSISTENTE DE CRÉDITO RURAL - Construção do Índice RAG")
    print("=" * 60)
    print(f"Diretório de PDFs: {args.raw_dir}")
    print(f"Corpus: {settings.corpus_path}")
    print(f"Índice FAISS: {settings.faiss_index_path}")
    print(f"Modelo de embedding: {settings.embed_model}")
    print(f"Chunk size: {settings.chunk_size} | Overlap: {settings.chunk_overlap}")
    print("=" * 60)

    pdf_files = list(args.raw_dir.glob("*.pdf")) if args.raw_dir.exists() else []
    if not pdf_files:
        print(f"\n⚠️  Nenhum PDF encontrado em: {args.raw_dir}")
        print("Adicione os PDFs dos documentos oficiais (MCR, SCR, IRPF, etc.) e execute novamente.")
        sys.exit(1)

    print(f"\nPDFs encontrados ({len(pdf_files)}):")
    for f in pdf_files:
        print(f"  - {f.name}")

    corpus, store, embedder = run_ingest(
        raw_dir=args.raw_dir,
        force_rebuild=args.force_rebuild,
    )

    print("\n" + "=" * 60)
    print("[OK] Indice construido com sucesso!")
    print(f"   Chunks indexados: {store.total_vectors}")
    print(f"   Dimensão dos vetores: {embedder.dimension}")
    print("\nAgora execute o assistente:")
    print("   streamlit run app/streamlit_app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
