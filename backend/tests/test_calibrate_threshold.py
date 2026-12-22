import json
from types import SimpleNamespace

import pytest

from scripts import calibrate_threshold as calibration


def _question(question_id, kind, expected_pages=()):
    return calibration.CalibrationQuestion(
        id=question_id,
        lang="fr",
        question=f"Question {question_id}",
        type=kind,
        expected_doc="cours_python.pdf" if kind == "in_scope" else None,
        expected_pages=tuple(expected_pages),
        reference_answer="Réponse" if kind == "in_scope" else None,
    )


def _result(question, score=None, hits=(), recalled=None):
    return calibration.QuestionResult(
        question=question,
        hits=tuple(hits),
        best_score=score,
        recalled_at_5=recalled,
    )


def _hit(source, page, score):
    return SimpleNamespace(
        chunk=SimpleNamespace(source=source, page_number=page),
        score=score,
    )


def test_load_dataset_reads_jsonl_and_validates_references(tmp_path):
    path = tmp_path / "calibration.jsonl"
    records = [
        {
            "id": "Q001",
            "lang": "fr",
            "question": "Question répondable ?",
            "type": "in_scope",
            "expected_doc": "cours_python.pdf",
            "expected_pages": [34],
            "reference_answer": "Une réponse vérifiable.",
        },
        {
            "id": "Q002",
            "lang": "fr",
            "question": "Question hors cours ?",
            "type": "out_of_scope",
            "expected_doc": None,
            "expected_pages": [],
            "reference_answer": None,
        },
    ]
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records),
        encoding="utf-8",
    )

    questions = calibration.load_dataset(path)

    assert [question.id for question in questions] == ["Q001", "Q002"]
    assert questions[0].expected_pages == (34,)
    assert questions[1].expected_doc is None


def test_load_dataset_rejects_malformed_jsonl(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text("{invalid}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        calibration.load_dataset(path)


def test_retrieve_questions_filters_in_scope_and_searches_out_of_scope_unfiltered(
    monkeypatch,
):
    calls = []

    def fake_search(query, k, doc=None):
        calls.append((query, k, doc))
        if doc:
            return [_hit(doc, 34, 0.82)]
        return [_hit("cours_python.pdf", 34, 0.61)]

    monkeypatch.setattr(calibration, "search", fake_search)
    questions = [
        _question("Q001", "in_scope", [34]),
        _question("Q002", "out_of_scope"),
    ]

    results = calibration.retrieve_questions(questions)

    assert calls == [
        ("Question Q001", 5, "cours_python.pdf"),
        ("Question Q002", 5, None),
    ]
    assert results[0].best_score == pytest.approx(0.82)
    assert results[0].recalled_at_5 is True
    assert results[1].recalled_at_5 is None


def test_retrieval_without_hits_has_no_score_and_is_not_recalled(monkeypatch):
    monkeypatch.setattr(calibration, "search", lambda *_args, **_kwargs: [])

    results = calibration.retrieve_questions([_question("Q001", "in_scope", [34])])

    assert results[0].best_score is None
    assert results[0].recalled_at_5 is False


def test_search_errors_are_not_silently_converted_to_scores(monkeypatch):
    def fail_search(*_args, **_kwargs):
        raise RuntimeError("ChromaDB unavailable")

    monkeypatch.setattr(calibration, "search", fail_search)

    with pytest.raises(RuntimeError, match="ChromaDB unavailable"):
        calibration.retrieve_questions([_question("Q001", "in_scope", [34])])


def test_calculate_metrics_counts_all_outcomes_and_rates():
    results = [
        _result(_question("Q001", "in_scope"), 0.8),
        _result(_question("Q002", "in_scope"), 0.2),
        _result(_question("Q003", "out_of_scope"), 0.7),
        _result(_question("Q004", "out_of_scope"), 0.1),
    ]

    metrics = calibration.calculate_metrics(results, threshold=0.5)

    assert (metrics.true_positives, metrics.false_positives) == (1, 1)
    assert (metrics.true_negatives, metrics.false_negatives) == (1, 1)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.false_acceptance_rate == pytest.approx(0.5)
    assert metrics.false_rejection_rate == pytest.approx(0.5)


def test_metrics_handle_empty_denominators_without_division_by_zero():
    metrics = calibration.calculate_metrics(
        [_result(_question("Q001", "in_scope"), None)],
        threshold=0.5,
    )

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.false_acceptance_rate == 0.0
    assert metrics.false_rejection_rate == 1.0


def test_candidate_thresholds_derive_from_scores_and_include_configuration():
    results = [
        _result(_question("Q001", "in_scope"), 0.4),
        _result(_question("Q002", "out_of_scope"), 0.8),
    ]

    candidates = calibration.candidate_thresholds(results, 0.6)

    assert 0.4 in candidates
    assert 0.6 in candidates
    assert 0.8 in candidates
    assert 0.6 == pytest.approx((0.4 + 0.8) / 2)


def test_configured_threshold_is_used_when_no_search_scores_exist():
    results = [_result(_question("Q001", "in_scope"), None)]

    assert calibration.candidate_thresholds(results, 0.73) == [0.73]
    assert calibration.select_best_threshold(results, [0.73]) is None


def test_configured_threshold_is_included_in_report_candidates(monkeypatch, capsys):
    results = [
        _result(_question("Q001", "in_scope"), 0.8, recalled=True),
        _result(_question("Q002", "out_of_scope"), 0.2),
    ]
    monkeypatch.setattr(calibration.settings, "retrieval_threshold", 0.73)

    calibration.print_report(results)

    output = capsys.readouterr().out
    assert "0.7300" in output
    assert "Seuil configuré (RETRIEVAL_THRESHOLD)" in output


def test_recall_at_5_uses_expected_document_and_pages():
    question = _question("Q001", "in_scope", [34, 35])
    results = [
        _result(
            question,
            score=0.9,
            hits=[
                _hit("other.pdf", 34, 0.9),
                _hit("cours_python.pdf", 36, 0.8),
            ],
            recalled=False,
        ),
        _result(
            _question("Q002", "in_scope", [50]),
            score=0.7,
            hits=[_hit("cours_python.pdf", 50, 0.7)],
            recalled=True,
        ),
    ]

    recalled, total, missed, recall = calibration.calculate_recall_at_5(results)

    assert (recalled, total, missed) == (1, 2, ["Q001"])
    assert recall == pytest.approx(0.5)


def test_recall_at_5_handles_no_in_scope_questions():
    recalled, total, missed, recall = calibration.calculate_recall_at_5(
        [_result(_question("Q001", "out_of_scope"), 0.4)]
    )

    assert (recalled, total, missed, recall) == (0, 0, [], 0.0)


def test_recall_flag_is_based_on_expected_document_and_page(monkeypatch):
    monkeypatch.setattr(
        calibration,
        "search",
        lambda *_args, **_kwargs: [_hit("cours_python.pdf", 35, 0.8)],
    )

    result = calibration.retrieve_questions(
        [_question("Q001", "in_scope", [34, 35])]
    )[0]

    assert result.recalled_at_5 is True
