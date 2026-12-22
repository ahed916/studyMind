from io import BytesIO

import pymupdf
import pytest

from app.ingestion import (
    CorruptPdfError,
    InvalidPdfError,
    NoExtractableTextError,
    SourceFileNotFoundError,
    ingest_pdf,
    _normalize_text,
)
from app.schemas import DocumentMetadata


def _write_pdf(path, page_texts):
    pdf = pymupdf.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_textbox(page.rect + (40, 40, -40, -40), text, fontsize=10)
    pdf.save(path)
    pdf.close()
    return path


def _metadata(path, **overrides):
    values = {
        "document_id": "source-document",
        "source": path.name,
        "course_name": "Informatique",
        "chapter": "Chapitre 2",
        "document_type": "course",
    }
    values.update(overrides)
    return DocumentMetadata(**values)


def test_pdf_normalization_only_repairs_broken_mapping_arrow():
    text = "R² → R²\n(x1, x2) 7→ ...\n7 → 8\nœuvre ﬁnale"
    normalized = _normalize_text(text)
    assert "R² → R²" in normalized
    assert "(x1, x2) ↦ ..." in normalized
    assert "7 → 8" in normalized
    assert "œuvre" in normalized
    assert "ﬁ" not in normalized


def test_extracts_text_from_pdf_and_keeps_real_page_numbers(tmp_path):
    pdf_path = _write_pdf(tmp_path / "course.pdf", ["Texte de la page un.", "Texte de la page deux."])

    result = ingest_pdf(pdf_path, _metadata(pdf_path))

    assert result.pages_extracted == 2
    assert [chunk.page_number for chunk in result.chunks] == [1, 2]
    assert "page un" in result.chunks[0].content
    assert "page deux" in result.chunks[1].content


def test_ingestion_reports_progress_for_each_pdf_page(tmp_path):
    pdf_path = _write_pdf(tmp_path / "progress.pdf", ["Page une.", "Page deux."])
    progress = []

    ingest_pdf(
        pdf_path,
        _metadata(pdf_path),
        on_progress=lambda done, total: progress.append((done, total)),
    )

    assert progress == [(1, 2), (2, 2)]


def test_long_page_generates_multiple_chunks(tmp_path):
    long_text = " ".join(
        f"Paragraphe {index}. Une phrase de cours suffisamment longue pour le découpage."
        for index in range(45)
    )
    pdf_path = _write_pdf(tmp_path / "long.pdf", [long_text])

    result = ingest_pdf(pdf_path, _metadata(pdf_path), chunk_size=300, overlap=60)

    assert len(result.chunks) > 1
    assert {chunk.page_number for chunk in result.chunks} == {1}


def test_chunks_overlap(tmp_path):
    long_text = " ".join(
        f"Segment {index} contient plusieurs mots distincts pour vérifier le chevauchement."
        for index in range(35)
    )
    pdf_path = _write_pdf(tmp_path / "overlap.pdf", [long_text])

    result = ingest_pdf(pdf_path, _metadata(pdf_path), chunk_size=250, overlap=60)

    first, second = result.chunks[:2]
    assert any(first.content[-length:] in second.content for length in range(20, 5, -1))


def test_chunk_metadata_is_complete(tmp_path):
    pdf_path = _write_pdf(tmp_path / "metadata.pdf", ["Contenu de cours."])
    metadata = _metadata(
        pdf_path,
        document_id="document-42",
        course_name="Algorithmique",
        chapter="Graphes",
        document_type="exam",
    )

    chunk = ingest_pdf(pdf_path, metadata).chunks[0]

    assert chunk.id
    assert chunk.document_id == "document-42"
    assert chunk.source == "metadata.pdf"
    assert chunk.page_number == 1
    assert chunk.course_name == "Algorithmique"
    assert chunk.chapter == "Graphes"
    assert chunk.document_type == "exam"
    assert chunk.content == "Contenu de cours."


def test_binary_file_stream_is_supported(tmp_path):
    pdf_path = _write_pdf(tmp_path / "stream.pdf", ["Contenu reçu en flux binaire."])
    pdf_stream = BytesIO(pdf_path.read_bytes())

    result = ingest_pdf(pdf_stream, _metadata(pdf_path))

    assert result.chunks[0].content == "Contenu reçu en flux binaire."


def test_repeated_headers_and_footers_are_removed(tmp_path):
    pdf = pymupdf.open()
    for page_number in range(1, 4):
        page = pdf.new_page()
        page.insert_text((72, 30), "En-tête du cours", fontsize=10)
        page.insert_text((72, 100), f"Contenu de la page {page_number}.", fontsize=10)
        page.insert_text((72, 810), "Université - document interne", fontsize=9)
    pdf_path = tmp_path / "repeated-margins.pdf"
    pdf.save(pdf_path)
    pdf.close()

    result = ingest_pdf(pdf_path, _metadata(pdf_path))

    assert all("En-tête du cours" not in chunk.content for chunk in result.chunks)
    assert all("document interne" not in chunk.content for chunk in result.chunks)
    assert all(f"page {number}" in result.chunks[number - 1].content for number in range(1, 4))


def test_hyphenated_line_break_is_rejoined(tmp_path):
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "trans-\nformation", fontsize=10)
    pdf_path = tmp_path / "line-break.pdf"
    pdf.save(pdf_path)
    pdf.close()

    result = ingest_pdf(pdf_path, _metadata(pdf_path))

    assert result.chunks[0].content == "transformation"


def test_empty_pdf_without_text_raises_explicit_error(tmp_path):
    pdf_path = _write_pdf(tmp_path / "empty.pdf", [""])

    with pytest.raises(NoExtractableTextError, match="OCR n'est pas pris en charge"):
        ingest_pdf(pdf_path, _metadata(pdf_path))


def test_missing_pdf_raises_explicit_error(tmp_path):
    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(SourceFileNotFoundError, match="introuvable"):
        ingest_pdf(pdf_path, _metadata(pdf_path))


def test_non_pdf_file_is_rejected(tmp_path):
    file_path = tmp_path / "not-a-pdf.pdf"
    file_path.write_text("ceci n'est pas un PDF", encoding="utf-8")

    with pytest.raises(InvalidPdfError, match="en-tête PDF"):
        ingest_pdf(file_path, _metadata(file_path))


def test_corrupt_pdf_is_reported(tmp_path):
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\ncontenu incomplet")

    with pytest.raises(CorruptPdfError):
        ingest_pdf(pdf_path, _metadata(pdf_path))


def test_blank_pages_are_reported_with_exact_page_numbers(tmp_path):
    pdf_path = _write_pdf(tmp_path / "blank-page.pdf", ["Texte présent.", "", "Autre texte."])

    result = ingest_pdf(pdf_path, _metadata(pdf_path))

    assert result.empty_page_numbers == [2]
    assert result.pages_with_text == 2
    assert "pages 2" in result.warnings[0]
    assert "OCR n'est pas pris en charge" in result.warnings[0]


def test_scanned_pdf_without_text_warns_that_ocr_is_unavailable(tmp_path):
    pdf_path = _write_pdf(tmp_path / "scanned.pdf", ["", ""])

    with pytest.raises(NoExtractableTextError, match="OCR n'est pas pris en charge"):
        ingest_pdf(pdf_path, _metadata(pdf_path))
