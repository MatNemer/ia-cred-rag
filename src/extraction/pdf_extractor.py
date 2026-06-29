"""
Etapa 1a: Extração de texto de PDFs.
Usa pymupdf (fitz) como primário, pypdf como fallback.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass
class PageText:
    """Texto extraído de uma única página."""
    source_file: str
    document_label: str
    page_number: int          # 1-based
    text: str

    @property
    def text_hash(self) -> str:
        return hashlib.md5(self.text.encode("utf-8")).hexdigest()[:8]


# Mapeamento de nome de arquivo para rótulo legível
DOCUMENT_LABELS: dict[str, str] = {
    "mcr": "MCR - Manual de Crédito Rural (Banco Central)",
    "scr": "SCR - Sistema de Informações de Crédito (Banco Central)",
    "irpf": "IRPF - Instrução Normativa Receita Federal",
    "senar": "CNA/SENAR - Cartilha de Crédito Rural",
    "cna": "CNA/SENAR - Cartilha de Crédito Rural",
}


def _get_document_label(filename: str) -> str:
    fname_lower = filename.lower()
    for key, label in DOCUMENT_LABELS.items():
        if key in fname_lower:
            return label
    return Path(filename).stem.replace("_", " ").title()


def _extract_with_pymupdf(pdf_path: Path) -> list[PageText]:
    import fitz  # pymupdf

    pages: list[PageText] = []
    label = _get_document_label(pdf_path.name)

    with fitz.open(str(pdf_path)) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if text.strip():
                pages.append(PageText(
                    source_file=pdf_path.name,
                    document_label=label,
                    page_number=page_num,
                    text=text,
                ))
    return pages


def _extract_with_pypdf(pdf_path: Path) -> list[PageText]:
    from pypdf import PdfReader

    pages: list[PageText] = []
    label = _get_document_label(pdf_path.name)
    reader = PdfReader(str(pdf_path))

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(PageText(
                source_file=pdf_path.name,
                document_label=label,
                page_number=page_num,
                text=text,
            ))
    return pages


def extract_pdf(pdf_path: Path) -> list[PageText]:
    """Extrai texto de um PDF, página por página."""
    try:
        pages = _extract_with_pymupdf(pdf_path)
        if pages:
            return pages
    except Exception:
        pass

    return _extract_with_pypdf(pdf_path)


def extract_all_pdfs(raw_dir: Path) -> list[PageText]:
    """Extrai texto de todos os PDFs em um diretório."""
    all_pages: list[PageText] = []
    pdf_files = sorted(raw_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"Nenhum PDF encontrado em: {raw_dir}")
        return all_pages

    for pdf_path in pdf_files:
        print(f"  Extraindo: {pdf_path.name}")
        pages = extract_pdf(pdf_path)
        print(f"    -> {len(pages)} páginas extraídas")
        all_pages.extend(pages)

    return all_pages
