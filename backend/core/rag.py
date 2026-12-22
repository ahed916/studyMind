"""Retrieval-augmented answer generation with validated citations."""

from __future__ import annotations

import re
import time
from typing import Any, Callable

from app.config import settings
from app.llm import LLMClient
from app.schemas import DocumentType, RagAnswer, RagCitation
from core.prompts import RAG_SYSTEM_PROMPT
from core.vectorstore import Hit, search


TOP_K = 5
DEFAULT_RETRIEVAL_THRESHOLD = 0.48
NOT_FOUND_MESSAGE = "Information non trouvée dans vos supports de cours."
NOT_FOUND_MESSAGE_EN = "Information not found in your course materials."
_FRENCH_WORDS = {
    "comment", "pourquoi", "quelle", "quelles", "quel", "quels", "les",
    "des", "une", "un", "est", "sont", "dans", "avec", "pour", "sur",
    "cours", "explique", "définir", "définition",
}
_ENGLISH_WORDS = {
    "what", "why", "how", "which", "the", "a", "an", "is", "are", "in",
    "with", "for", "on", "course", "explain", "define", "does", "can",
}


Citation = RagCitation


def answer(
    question: str,
    course: str | None = None,
    k: int = TOP_K,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
    document_type: DocumentType = "course",
) -> RagAnswer:
    """Retrieve course passages and generate a citation-backed answer."""
    started = time.perf_counter()

    if not question.strip():
        raise ValueError("question must not be empty.")
    if k < 1:
        raise ValueError("k must be at least 1.")
    if document_type not in {"course", "exam"}:
        raise ValueError("document_type must be 'course' or 'exam'.")

    hits = search(
        question,
        k,
        course=course,
        document_type=document_type,
    )
    threshold = (
        settings.retrieval_threshold
        if settings.retrieval_threshold is not None
        else DEFAULT_RETRIEVAL_THRESHOLD
    )

    vector_relevance = max(
        (
            hit.vector_max_score
            if hit.vector_max_score is not None
            else hit.score
            for hit in hits
        ),
        default=0.0,
    )
    if not hits or vector_relevance < threshold:
        return _not_found_result(started, question)

    context = _build_context(hits)
    prompt = (
        "Question:\n"
        f"{question}\n\n"
        "Numéroter les passages ci-dessous utilise les identifiants [n]. "
        "Pour plusieurs sources, écris des références individuelles comme [1] [3], "
        "jamais sous la forme groupée [1,3]. "
        "La réponse doit être en français si la question est en français, "
        "et en anglais si la question est en anglais.\n\n"
        "Passages récupérés:\n"
        f"{context}"
    )

    llm = (
        LLMClient()
        if event_callback is None
        else LLMClient(event_callback=event_callback)
    )
    try:
        generated = llm.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.2,
        )
    except Exception:
        raise

    elapsed = time.perf_counter() - started
    if not generated or not generated.strip():
        from app.llm import LLMError

        raise LLMError("The LLM returned an empty response.")
    if "INFO_NOT_FOUND" in generated:
        return _not_found_result(started, question, elapsed)

    valid_numbers = _extract_valid_citations(generated, hits)
    cleaned_answer = _remove_invalid_citations(generated, len(hits))
    citations = [_citation_from_hit(number, hits[number - 1]) for number in valid_numbers]
    if not citations:
        return _not_found_result(started, question, elapsed)
    cleaned_answer = _append_sources(cleaned_answer, citations)

    return RagAnswer(
        answer=cleaned_answer.strip(),
        citations=citations,
        found=True,
        uncited=False,
        latency_ms=_latency_ms(started, elapsed),
    )


def _build_context(hits: list[Hit]) -> str:
    """Format retrieved chunks with stable dynamic citation numbers."""
    blocks = []
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        blocks.append(
            f"[{number}] Document : {chunk.source} | Page : {chunk.page_number}\n"
            f"Contenu : {chunk.content}"
        )
    return "\n\n".join(blocks)


def _extract_valid_citations(generated: str, hits: list[Hit]) -> list[int]:
    """Return valid citation numbers in first-occurrence order."""
    valid_numbers = []
    for group in re.findall(r"\[([\d,\s]+)\]", generated):
        for number_text in re.split(r"[,\s]+", group):
            if not number_text:
                continue
            number = int(number_text)
            if 1 <= number <= len(hits) and number not in valid_numbers:
                valid_numbers.append(number)
    return valid_numbers


def _remove_invalid_citations(generated: str, passage_count: int) -> str:
    """Remove citation markers outside the supplied passage range."""
    def replace_group(match: re.Match[str]) -> str:
        numbers = [
            int(number_text)
            for number_text in re.split(r"[,\s]+", match.group(1))
            if number_text
        ]
        valid = [
            number
            for number in numbers
            if 1 <= number <= passage_count
        ]
        return " ".join(f"[{number}]" for number in valid)

    grouped = re.sub(r"\[([\d,\s]+)\]", replace_group, generated)
    return re.sub(
        r"\[(\d+)\]",
        lambda match: (
            match.group(0)
            if 1 <= int(match.group(1)) <= passage_count
            else ""
        ),
        grouped,
    )


def _citation_from_hit(number: int, hit: Hit) -> RagCitation:
    """Build a citation only from retrieved chunk metadata."""
    chunk = hit.chunk
    return RagCitation(
        doc=chunk.source,
        course=chunk.course_name,
        page=chunk.page_number,
        chunk_id=chunk.id,
        score=hit.score,
    )


def _append_sources(answer: str, citations: list[RagCitation]) -> str:
    """Append a deduplicated sources line in the question's likely language."""
    unique: list[tuple[str, str, int]] = []
    for citation in citations:
        source = (citation.course, citation.doc, citation.page)
        if source not in unique:
            unique.append(source)

    source_text = "; ".join(
        f"{course}, {doc}, {page}" for course, doc, page in unique
    )
    return f"{answer.rstrip()}\n\nSources : {source_text}"


def _not_found_result(
    started: float,
    question: str,
    elapsed: float | None = None,
) -> RagAnswer:
    """Return the exact refusal for retrieval failure or insufficient similarity."""
    return RagAnswer(
        answer=_not_found_message(question),
        citations=[],
        found=False,
        uncited=False,
        latency_ms=_latency_ms(started, elapsed),
    )


def _not_found_message(question: str) -> str:
    words = set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", question.casefold()))
    french_score = len(words & _FRENCH_WORDS)
    english_score = len(words & _ENGLISH_WORDS)
    if english_score > french_score:
        return NOT_FOUND_MESSAGE_EN
    return NOT_FOUND_MESSAGE


def _latency_ms(started: float, elapsed: float | None = None) -> float:
    """Convert elapsed wall time to milliseconds."""
    if elapsed is None:
        elapsed = time.perf_counter() - started
    return round(elapsed * 1000.0, 3)
