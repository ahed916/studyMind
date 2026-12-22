from unittest.mock import Mock

import pytest

from app.config import settings
from app.llm import LLMError
from app.schemas import DocumentChunk
from core.rag import (
    NOT_FOUND_MESSAGE,
    NOT_FOUND_MESSAGE_EN,
    RagAnswer,
    RagCitation,
    answer,
)
from core.vectorstore import Hit


def _hit(
    chunk_id: str = "chunk-1",
    source: str = "cours_python.pdf",
    course: str = "Python",
    page: int = 34,
    content: str = "Les noms de variables commencent par une lettre.",
    score: float = 0.82,
) -> Hit:
    chunk = DocumentChunk(
        id=chunk_id,
        document_id=f"id-{source}",
        content=content,
        page_number=page,
        course_name=course,
        chapter=None,
        document_type="course",
        source=source,
    )
    return Hit(chunk=chunk, score=score)


def _mock_llm(monkeypatch, response: str) -> Mock:
    llm = Mock()
    llm.generate.return_value = response
    monkeypatch.setattr("core.rag.LLMClient", lambda: llm)
    return llm


def test_answer_in_french_with_valid_citation(monkeypatch):
    llm = _mock_llm(
        monkeypatch,
        "Le nom commence par une lettre [1].",
    )
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [_hit()])

    result = answer("Quelles sont les règles de nommage ?", k=5)

    assert isinstance(result, RagAnswer)
    assert "Le nom commence par une lettre [1]" in result.answer
    assert result.found is True
    assert result.uncited is False
    assert result.citations == [
        RagCitation(
            doc="cours_python.pdf",
            course="Python",
            page=34,
            chunk_id="chunk-1",
            score=0.82,
        )
    ]
    llm.generate.assert_called_once()


def test_answer_in_english(monkeypatch):
    llm = _mock_llm(
        monkeypatch,
        "The variable name starts with a letter [1].",
    )
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [
            _hit(content="A variable name starts with a letter.")
        ],
    )

    result = answer("How should a variable be named?", k=5)

    assert "The variable name starts with a letter [1]" in result.answer
    assert result.found is True
    llm.generate.assert_called_once()


def test_out_of_scope_low_score_returns_exact_refusal(monkeypatch):
    llm = Mock()
    monkeypatch.setattr("core.rag.LLMClient", lambda: llm)
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [_hit(score=0.479)],
    )

    result = answer("Comment créer une API REST ?", k=5)

    assert result.answer == NOT_FOUND_MESSAGE
    assert result.found is False
    assert result.uncited is False
    llm.generate.assert_not_called()


def test_default_retrieval_threshold_is_point_48(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_threshold", None)
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [_hit(score=0.479)],
    )
    llm = Mock()
    monkeypatch.setattr("core.rag.LLMClient", lambda: llm)

    result = answer("Question au seuil par défaut", k=5)

    assert result.answer == NOT_FOUND_MESSAGE
    llm.generate.assert_not_called()


def test_default_threshold_accepts_relevant_passage_below_old_cutoff(monkeypatch):
    llm = _mock_llm(monkeypatch, "Réponse documentée [1].")
    monkeypatch.setattr(settings, "retrieval_threshold", None)
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [_hit(score=0.493)],
    )

    result = answer("Question sur le passage", k=5)

    assert result.found is True
    assert result.citations[0].score == pytest.approx(0.493)
    llm.generate.assert_called_once()


def test_hybrid_ranking_keeps_rag_threshold_and_citation_score_vector_based(
    monkeypatch,
):
    llm = _mock_llm(monkeypatch, "Réponse étayée [1].")
    hit = _hit(score=0.2)
    hit = Hit(chunk=hit.chunk, score=hit.score, vector_max_score=0.9)
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [hit])

    result = answer("Question pertinente", k=1)

    assert result.found is True
    assert result.citations[0].score == pytest.approx(0.2)
    llm.generate.assert_called_once()


def test_hybrid_out_of_scope_question_still_uses_vector_threshold(monkeypatch):
    llm = Mock()
    monkeypatch.setattr("core.rag.LLMClient", lambda: llm)
    hit = _hit(score=0.95)
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [
            Hit(chunk=hit.chunk, score=hit.score, vector_max_score=0.479)
        ],
    )

    result = answer("Comment créer une API REST ?", k=5)

    assert result.answer == NOT_FOUND_MESSAGE
    assert result.found is False
    llm.generate.assert_not_called()


def test_no_chroma_results_returns_exact_refusal(monkeypatch):
    llm = Mock()
    monkeypatch.setattr("core.rag.LLMClient", lambda: llm)
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [])

    result = answer("Question inconnue", k=5)

    assert result.answer == NOT_FOUND_MESSAGE
    assert result.found is False
    llm.generate.assert_not_called()


def test_max_score_above_threshold_calls_llm_when_first_hit_is_below_threshold(monkeypatch):
    llm = Mock()
    llm.generate.return_value = "Réponse [2]."
    monkeypatch.setattr("core.rag.LLMClient", lambda: llm)
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [
            _hit(score=0.5887),
            _hit(chunk_id="chunk-2", page=35, score=0.65),
        ],
    )

    result = answer("Question au-dessus du seuil", k=5)

    assert result.answer != NOT_FOUND_MESSAGE
    assert result.found is True
    llm.generate.assert_called_once()


def test_citation_uses_retrieved_metadata(monkeypatch):
    _mock_llm(monkeypatch, "La réponse [1].")
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [
            _hit(source="cours_machine_learning.pdf", course="ML", page=78)
        ],
    )

    result = answer("Question", k=5)

    assert result.citations[0].doc == "cours_machine_learning.pdf"
    assert result.citations[0].course == "ML"
    assert result.citations[0].page == 78


def test_invented_citation_is_removed(monkeypatch):
    _mock_llm(monkeypatch, "Une affirmation [99].")
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [_hit()])

    result = answer("Question", k=5)

    assert "[99]" not in result.answer
    assert result.answer == NOT_FOUND_MESSAGE
    assert result.citations == []
    assert result.found is False
    assert result.uncited is False


def test_grouped_citations_are_normalized_to_individual_references(monkeypatch):
    _mock_llm(monkeypatch, "Une affirmation étayée [1,3].")
    monkeypatch.setattr(
        "core.rag.search",
        lambda *_args, **_kwargs: [
            _hit(chunk_id="chunk-1"),
            _hit(chunk_id="chunk-2", page=35),
            _hit(chunk_id="chunk-3", page=36),
        ],
    )

    result = answer("Question", k=3)

    assert result.found is True
    assert [citation.chunk_id for citation in result.citations] == [
        "chunk-1",
        "chunk-3",
    ]
    assert "[1,3]" not in result.answer


def test_response_without_valid_citation_is_refused(monkeypatch):
    _mock_llm(monkeypatch, "Une réponse sans référence.")
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [_hit()])

    result = answer("Question", k=5)

    assert result.answer == NOT_FOUND_MESSAGE
    assert result.found is False
    assert result.uncited is False
    assert result.citations == []


@pytest.mark.parametrize(
    ("generated", "should_refuse"),
    [
        ("INFO_NOT_FOUND", True),
        ("Réponse documentée [1]. INFO_NOT_FOUND", True),
        ("Avant INFO_NOT_FOUND après [1].", True),
        ("Réponse normale [1].", False),
    ],
)
def test_info_not_found_marker_returns_exact_refusal_anywhere(
    monkeypatch, generated, should_refuse
):
    _mock_llm(monkeypatch, generated)
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [_hit()])

    result = answer("Question de test", k=5)

    if should_refuse:
        assert result.answer == NOT_FOUND_MESSAGE
        assert result.found is False
        assert result.uncited is False
        assert result.citations == []
    else:
        assert result.answer.startswith("Réponse normale [1].")
        assert result.found is True
        assert result.citations


def test_llm_error_is_preserved_and_not_converted_to_answer(monkeypatch):
    llm = Mock()
    llm.generate.side_effect = LLMError("Ollama unavailable")
    monkeypatch.setattr("core.rag.LLMClient", lambda: llm)
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [_hit()])

    with pytest.raises(LLMError, match="Ollama unavailable"):
        answer("Question", k=5)


def test_empty_llm_response_is_rejected(monkeypatch):
    _mock_llm(monkeypatch, "   ")
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: [_hit()])

    with pytest.raises(LLMError, match="empty response"):
        answer("Question", k=5)


def test_course_and_document_type_filters_are_passed_to_search(monkeypatch):
    calls = []

    def fake_search(query, k, course=None, doc=None, document_type="course"):
        calls.append((query, k, course, doc, document_type))
        return [_hit()]

    _mock_llm(monkeypatch, "Réponse [1].")
    monkeypatch.setattr("core.rag.search", fake_search)

    answer("Question", course="Python", k=3, document_type="exam")

    assert calls == [("Question", 3, "Python", None, "exam")]


@pytest.mark.parametrize("language", ["fr", "en"])
@pytest.mark.parametrize(
    "scenario",
    [
        "valid_single",
        "valid_multiple",
        "valid_grouped",
        "valid_duplicate",
        "valid_mixed",
        "uncited",
        "invalid_only",
        "claimed_missing_page",
        "claimed_missing_document",
        "llm_refusal",
        "no_hits",
        "below_threshold",
    ],
)
def test_citation_and_refusal_contract_in_french_and_english(
    monkeypatch, language, scenario
):
    question = (
        "Quelle est la notion étudiée ?"
        if language == "fr"
        else "What concept is being studied?"
    )
    one_hit = _hit(source="lecture.pdf", course="Python", page=34)
    two_hits = [
        one_hit,
        _hit(chunk_id="chunk-2", source="graphs.pdf", course="Math", page=12),
    ]
    generated = {
        "valid_single": "Réponse étayée [1]." if language == "fr" else "Supported answer [1].",
        "valid_multiple": "Réponse [1] [2]." if language == "fr" else "Answer [1] [2].",
        "valid_grouped": "Réponse [1,2]." if language == "fr" else "Answer [1,2].",
        "valid_duplicate": "Réponse [1] puis [1]." if language == "fr" else "Answer [1] then [1].",
        "valid_mixed": "Réponse [99] et [1]." if language == "fr" else "Answer [99] and [1].",
        "uncited": "Réponse sans source." if language == "fr" else "Answer without a source.",
        "invalid_only": "Réponse [99]." if language == "fr" else "Answer [99].",
        "claimed_missing_page": (
            "Source: lecture.pdf, page 999."
            if language == "en"
            else "Source : lecture.pdf, page 999."
        ),
        "claimed_missing_document": (
            "Source: absent.pdf, page 34."
            if language == "en"
            else "Source : absent.pdf, page 34."
        ),
        "llm_refusal": "INFO_NOT_FOUND",
    }
    refusal = NOT_FOUND_MESSAGE if language == "fr" else NOT_FOUND_MESSAGE_EN
    is_valid = scenario.startswith("valid_")
    hits = [] if scenario == "no_hits" else [one_hit]
    if scenario in {"valid_multiple", "valid_grouped"}:
        hits = two_hits
    if scenario == "below_threshold":
        hits = [_hit(score=0.479)]
    llm = _mock_llm(monkeypatch, generated.get(scenario, "unused [1]."))
    monkeypatch.setattr("core.rag.search", lambda *_args, **_kwargs: hits)

    result = answer(question, k=5)

    if is_valid:
        assert result.found is True
        assert result.uncited is False
        assert result.citations
        expected_sources = ["Python, lecture.pdf, 34"]
        if scenario in {"valid_multiple", "valid_grouped"}:
            expected_sources.append("Math, graphs.pdf, 12")
        assert result.answer.splitlines()[-1] == "Sources : " + "; ".join(
            expected_sources
        )
        if scenario in {"valid_multiple", "valid_grouped"}:
            assert "Math, graphs.pdf, 12" in result.answer
        if scenario == "valid_duplicate":
            assert len(result.citations) == 1
        if scenario == "valid_mixed":
            assert "[99]" not in result.answer
    else:
        assert result.answer == refusal
        assert result.found is False
        assert result.uncited is False
        assert result.citations == []
    if scenario in {"no_hits", "below_threshold"}:
        llm.generate.assert_not_called()
    elif scenario == "llm_refusal" or scenario in {
        "uncited",
        "invalid_only",
        "claimed_missing_page",
        "claimed_missing_document",
    }:
        llm.generate.assert_called_once()
