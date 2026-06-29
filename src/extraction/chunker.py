"""
Etapa 1b: Segmentação de texto em chunks com metadados.
Armazena resultado em formato JSON.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.extraction.pdf_extractor import PageText

# Separadores hierárquicos para documentos legais brasileiros
LEGAL_SEPARATORS = [
    "\n\nArtigo", "\n\nArt.", "\n\nCAP",
    "\n\nSEÇÃO", "\n\nSeção", "\n\nSECAO",
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]


@dataclass
class Chunk:
    """Trecho segmentado de documento com metadados."""
    chunk_id: int
    text: str
    source_file: str
    document_label: str
    page_number: int
    char_offset: int
    chunk_hash: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def _make_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Segmenta páginas em chunks menores com metadados."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=LEGAL_SEPARATORS,
        length_function=len,
        is_separator_regex=False,
    )

    chunks: list[Chunk] = []
    chunk_id = 0

    for page in pages:
        texts = splitter.split_text(page.text)
        char_offset = 0

        for text in texts:
            text = text.strip()
            if len(text) < 30:  # descarta fragmentos muito curtos
                continue

            chunks.append(Chunk(
                chunk_id=chunk_id,
                text=text,
                source_file=page.source_file,
                document_label=page.document_label,
                page_number=page.page_number,
                char_offset=char_offset,
                chunk_hash=_make_hash(text),
            ))
            char_offset += len(text)
            chunk_id += 1

    return chunks


def save_corpus(chunks: list[Chunk], output_path: Path) -> None:
    """Salva corpus em formato JSON (UTF-8)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = [c.to_dict() for c in chunks]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Corpus salvo: {len(chunks)} chunks em {output_path}")


def load_corpus(corpus_path: Path) -> list[Chunk]:
    """Carrega corpus do JSON."""
    with open(corpus_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [Chunk.from_dict(d) for d in data]
