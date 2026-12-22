"""Local PDF text extraction and page-preserving chunking."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import BinaryIO, Callable

import pymupdf

from .schemas import DocumentChunk, DocumentMetadata, IngestionResult


CHUNK_SIZE = 500
CHUNK_OVERLAP = 75
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})
_BROKEN_GLYPH = re.compile(r"(?:�|□)")
_PDF_HEADER = re.compile(rb"%PDF-", re.IGNORECASE)
_BROKEN_WORD = re.compile(
    r"(?<=[A-Za-zÀ-ÖØ-öø-ÿ])-\s*\n\s*(?=[a-zà-öø-ÿ])"
)
_SENTENCE_END = re.compile(r"""[.!?](?:["'’)]*)\s+""")


class IngestionError(Exception):
    """Base class for expected PDF ingestion failures."""


class SourceFileNotFoundError(IngestionError):
    """Raised when the requested PDF path does not exist."""


class InvalidPdfError(IngestionError):
    """Raised when the source is not a PDF file."""


class CorruptPdfError(IngestionError):
    """Raised when a PDF cannot be opened or read."""


class EmptyPdfError(IngestionError):
    """Raised when a valid PDF contains no pages."""


class NoExtractableTextError(IngestionError):
    """Raised when no page contains text; OCR is not provided."""


class PdfExtractionError(IngestionError):
    """Raised when text extraction fails."""


PdfSource = str | Path | bytes | bytearray | BinaryIO


def ingest_pdf(
    pdf_source: PdfSource,
    metadata: DocumentMetadata,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    on_progress: Callable[[int, int], None] | None = None,
) -> IngestionResult:
    """Extract, clean, and chunk a PDF while retaining exact page provenance."""
    _validate_chunk_settings(chunk_size, overlap)
    pdf_bytes = _read_pdf_bytes(pdf_source, metadata.source)
    try:
        pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (
        pymupdf.FileDataError,
        pymupdf.EmptyFileError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise CorruptPdfError(f"Impossible d'ouvrir le PDF « {metadata.source} ».") from exc

    with pdf:
        if pdf.needs_pass:
            raise PdfExtractionError(
                f"Le PDF « {metadata.source} » est protégé par mot de passe."
            )
        if pdf.page_count == 0:
            raise EmptyPdfError(f"Le PDF « {metadata.source} » ne contient aucune page.")

        raw_pages: list[str] = []
        try:
            page_count = pdf.page_count
            for page_number, page in enumerate(pdf, start=1):
                raw_pages.append(page.get_text("text", sort=True))
                if on_progress is not None:
                    on_progress(page_number, page_count)
        except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
            raise PdfExtractionError(
                f"Échec de l'extraction du PDF « {metadata.source} »."
            ) from exc

    cleaned_pages = _clean_pages(raw_pages)
    empty_page_numbers = [
        page_number
        for page_number, text in enumerate(cleaned_pages, start=1)
        if not text
    ]
    pages_with_text = len(cleaned_pages) - len(empty_page_numbers)
    if pages_with_text == 0:
        raise NoExtractableTextError(
            f"Aucun texte exploitable dans « {metadata.source} ». "
            "Le document semble scanné ou vide; l'OCR n'est pas pris en charge."
        )

    chunks = [
        DocumentChunk(
            document_id=metadata.document_id,
            content=chunk_text,
            page_number=page_number,
            course_name=metadata.course_name,
            chapter=metadata.chapter,
            document_type=metadata.document_type,
            source=metadata.source,
        )
        for page_number, page_text in enumerate(cleaned_pages, start=1)
        for chunk_text in _chunk_text(page_text, chunk_size, overlap)
    ]
    warnings = []
    if empty_page_numbers:
        page_list = ", ".join(str(number) for number in empty_page_numbers)
        warnings.append(
            f"Aucun texte extrait des pages {page_list}; elles peuvent être scannées. "
            "L'OCR n'est pas pris en charge."
        )

    return IngestionResult(
        metadata=metadata,
        pages_extracted=len(raw_pages),
        pages_with_text=pages_with_text,
        empty_page_numbers=empty_page_numbers,
        chunks=chunks,
        warnings=warnings,
    )


def _validate_chunk_settings(chunk_size: int, overlap: int) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size doit être supérieur à zéro.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit être compris entre zéro et chunk_size exclus.")


def _read_pdf_bytes(source: PdfSource, fallback_name: str) -> bytes:
    source_name = fallback_name
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise SourceFileNotFoundError(f"Fichier introuvable : {path}.")
        if not path.is_file():
            raise InvalidPdfError(f"La source PDF n'est pas un fichier : {path}.")
        source_name = path.name
        if path.suffix.lower() != ".pdf":
            raise InvalidPdfError(f"Le fichier « {source_name} » n'est pas un PDF.")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise PdfExtractionError(f"Impossible de lire « {source_name} ».") from exc
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        source_name = Path(str(getattr(source, "name", fallback_name))).name
        if Path(source_name).suffix.lower() != ".pdf":
            raise InvalidPdfError(f"Le fichier « {source_name} » n'est pas un PDF.")
        try:
            if source.seekable():
                source.seek(0)
            data = source.read()
        except (OSError, ValueError) as exc:
            raise PdfExtractionError(f"Impossible de lire « {source_name} ».") from exc
        if not isinstance(data, bytes):
            raise InvalidPdfError("La source doit contenir des octets PDF.")

    if Path(source_name).suffix.lower() != ".pdf":
        raise InvalidPdfError(f"Le fichier « {source_name} » n'est pas un PDF.")
    if not _PDF_HEADER.search(data[:1024]):
        raise InvalidPdfError(f"Le fichier « {source_name} » n'a pas d'en-tête PDF valide.")
    return data


def _clean_pages(raw_pages: list[str]) -> list[str]:
    normalized = [_normalize_text(text) for text in raw_pages]
    repeat_threshold = max(2, math.ceil(len(normalized) * 0.6))
    line_pages: dict[str, set[int]] = defaultdict(set)
    edge_lines: list[set[str]] = []
    for page_number, text in enumerate(normalized):
        lines = [line for line in text.splitlines() if line.strip()]
        edges = set(lines[:2] + lines[-2:])
        edge_lines.append(edges)
        for line in edges:
            if len(line) <= 120:
                line_pages[line].add(page_number)
    repeated = {line for line, pages in line_pages.items() if len(pages) >= repeat_threshold}
    cleaned = []
    for text, edges in zip(normalized, edge_lines):
        lines = text.splitlines()
        cleaned.append("\n".join(line for line in lines if line not in repeated or line not in edges).strip())
    return cleaned


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(str.maketrans({"\uf061": "α", "\uf066": "φ", "\uf06c": "λ", "\uf0ce": "∈", "\uf0e8": "⟨", "\uf0e9": "⟩"}))
    text = re.sub(r"[\ue000-\uf8ff\ufffd]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    text = text.translate(_LIGATURES)
    text = text.replace(") 7→", ") ↦")
    text = _BROKEN_WORD.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", normalized)
    return normalized.strip()


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _preferred_boundary(text, start, end)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
        while start < end and text[start].isspace():
            start += 1
    return chunks


def _preferred_boundary(text: str, start: int, end: int) -> int:
    search_start = start + max(1, (end - start) // 2)
    window = text[search_start:end]
    paragraph = window.rfind("\n\n")
    if paragraph >= 0:
        return search_start + paragraph + 2
    sentence_matches = list(_SENTENCE_END.finditer(window))
    if sentence_matches:
        return search_start + sentence_matches[-1].end()
    line_break = window.rfind("\n")
    if line_break >= 0:
        return search_start + line_break + 1
    space = window.rfind(" ")
    if space >= 0:
        return search_start + space + 1
    return end
