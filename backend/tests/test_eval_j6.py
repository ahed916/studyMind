import json
import os
import unicodedata
from unittest.mock import Mock
from pathlib import Path

import pytest

from app.schemas import DocumentChunk, RagAnswer, RagCitation
from eval import run_eval as ev
from scripts import eval_misses


PASSAGE_EXPORT_PATH = Path(
    os.environ.get(
        "STUDYMIND_PASSAGES_JSONL",
        "__not_configured__/passages.jsonl",
    )
)


@pytest.fixture(scope="module")
def provided_passages():
    if not PASSAGE_EXPORT_PATH.is_file():
        pytest.skip("The user-provided passage export is not available.")
    with PASSAGE_EXPORT_PATH.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _normalize_evidence(value):
    normalized = unicodedata.normalize("NFKD", value.casefold())
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(
        "".join(char for char in normalized if not unicodedata.combining(char)).split()
    )

def question(answerable=True):
    return ev.EvalQuestion("q1", "fr", "Question ?", "cours.pdf" if answerable else None, (2,) if answerable else (), "Réponse" if answerable else None, answerable)

def result(answer="Réponse"):
    return RagAnswer(answer=answer, citations=[RagCitation(doc="cours.pdf", course="Python", page=2, chunk_id="c1", score=0.9)], found=True, uncited=False, latency_ms=10)

def test_calculate_latency_percentiles():
    data = ev.calculate_latency([10, 20, 30, 40, 50])
    assert data["p50"] == 30 and data["p95"] == 48
    assert ev.calculate_latency([])["p95"] is None

def test_error_and_refusal_counts():
    assert ev.calculate_correct_refusals([(question(False), result(ev.NOT_FOUND_MESSAGE))]) == (1, 1, 1.0)
    assert ev.calculate_false_refusals([(question(True), result(ev.NOT_FOUND_MESSAGE))]) == (1, 1, 1.0)
    assert ev.calculate_correct_refusals([(question(False), result(ev.NOT_FOUND_MESSAGE_EN))]) == (1, 1, 1.0)
    assert ev.calculate_false_refusals([(question(True), result(ev.NOT_FOUND_MESSAGE_EN))]) == (1, 1, 1.0)

def test_cache_round_trip(tmp_path):
    cache = ev.JsonCache(tmp_path / "cache.json"); cache.put("responses", "k", {"answer": "ok"})
    assert ev.JsonCache(tmp_path / "cache.json").get("responses", "k") == {"answer": "ok"}


@pytest.mark.parametrize("contents", ["", "{invalid json"])
def test_empty_or_corrupt_cache_starts_empty_and_can_be_rewritten(tmp_path, contents):
    path = tmp_path / "nested" / "cache.json"
    path.parent.mkdir()
    path.write_text(contents, encoding="utf-8")

    cache = ev.JsonCache(path)

    assert cache.data == {}
    assert cache.get("responses", "missing") is None
    cache.put("responses", "answer", {"value": "ok"})
    assert ev.JsonCache(path).get("responses", "answer") == {"value": "ok"}
    assert list(path.parent.glob("*.tmp")) == []


def test_missing_cache_starts_empty(tmp_path):
    cache = ev.JsonCache(tmp_path / "missing.json")

    assert cache.data == {}
    assert cache.get("responses", "missing") is None


def test_validate_citations():
    hit = Mock(); hit.chunk.source = "cours.pdf"; hit.chunk.page_number = 2; hit.chunk.id = "c1"
    assert ev.validate_citations(result(), [hit])["valid_citations"] == 1

def test_judge_output_and_cache(tmp_path, monkeypatch):
    cache = ev.JsonCache(tmp_path / "cache.json"); client = Mock()
    client.generate.return_value = '{"supported_claims":["x"],"unsupported_claims":[],"score":0.9}'
    monkeypatch.setattr(ev, "LLMClient", lambda **kwargs: client)
    value = ev.run_judge(question(), result(), [], cache, "key", True)
    assert value["evaluated"] is True

def test_run_evaluation_structure(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.jsonl"; rows = []
    for i in range(40):
        rows.append({"id": f"q{i}", "lang": "fr", "question": "Q", "expected_doc": "x.pdf" if i < 32 else None, "expected_pages": [1] if i < 32 else [], "reference_answer": "A" if i < 32 else None, "answerable": i < 32})
    dataset.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf8")
    hit = Mock(); hit.chunk.source="x.pdf"; hit.chunk.page_number=1; hit.chunk.id="c"; hit.score=.9
    monkeypatch.setattr(ev, "search", lambda *args, **kwargs: [hit]); monkeypatch.setattr(ev, "answer", lambda *args, **kwargs: result()); monkeypatch.setattr(ev, "build_run_config", lambda *args, **kwargs: {})
    report = ev.run_evaluation(dataset, 1, 0, False, True)
    assert {"outcomes", "latency_ms", "questions", "recall_counts"} <= report.keys()


@pytest.mark.parametrize(
    ("matching_rank", "expected_recall"),
    [
        (1, (1.0, 1.0, 1.0)),
        (3, (0.0, 1.0, 1.0)),
        (5, (0.0, 0.0, 1.0)),
        (None, (0.0, 0.0, 0.0)),
    ],
)
def test_new_dataset_recall_uses_course_name_and_expected_doc_page(
    tmp_path, monkeypatch, matching_rank, expected_recall
):
    dataset = tmp_path / "new-format.jsonl"
    dataset.write_text(
        json.dumps({
            "id": "new-1",
            "lang": "fr",
            "course": "cours_python",
            "question": "Question sur les variables ?",
            "expected_doc": "cours_python.pdf",
            "expected_pages": [34],
            "reference_answer": "Une variable possède un nom.",
            "reference_keywords": ["variable"],
            "answerable": True,
        }),
        encoding="utf-8",
    )
    hits = []
    for rank in range(1, 6):
        matching = rank == matching_rank
        chunk = DocumentChunk(
            id=f"chunk-{rank}",
            document_id="document-1",
            content="Passage de test",
            page_number=34 if matching else 1,
            course_name="cours_python",
            document_type="course",
            source="cours_python.pdf" if matching else "other.pdf",
        )
        hits.append(ev.Hit(chunk=chunk, score=0.9))
    cited_hit = hits[0]
    answer_result = RagAnswer(
        answer="Réponse étayée [1].",
        citations=[
            RagCitation(
                doc=cited_hit.chunk.source,
                course=cited_hit.chunk.course_name,
                page=cited_hit.chunk.page_number,
                chunk_id=cited_hit.chunk.id,
                score=0.9,
            )
        ],
        found=True,
        uncited=False,
        latency_ms=10,
    )
    monkeypatch.setattr(ev, "search", lambda *_args, **_kwargs: hits)
    monkeypatch.setattr(ev, "answer", lambda *_args, **_kwargs: answer_result)
    monkeypatch.setattr(
        ev, "build_run_config", lambda *_args, **_kwargs: {"collection_name": "test"}
    )

    report = ev.run_evaluation(dataset, None, 0, False, True)

    assert (
        report["recall_at_1"],
        report["recall_at_3"],
        report["recall_at_5"],
    ) == expected_recall
    if matching_rank is None:
        assert report["warnings"] == [ev.RECALL_SUSPECT_WARNING]
        monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path / "results")
        _json_path, markdown_path = ev.write_reports(report, label="recall-suspect")
        assert ev.RECALL_SUSPECT_WARNING in markdown_path.read_text(
            encoding="utf-8-sig"
        )
    else:
        assert report["warnings"] == []


def test_main_returns_nonzero_when_recall_is_suspect(tmp_path, monkeypatch, capsys):
    report = {
        "total_questions": 54,
        "cache": {"hits": 0, "computed": 54},
        "latency_slo": {"passed": True, "violations": []},
        "warnings": [ev.RECALL_SUSPECT_WARNING],
    }
    monkeypatch.setattr(ev, "run_evaluation", lambda **_kwargs: report)
    monkeypatch.setattr(
        ev, "write_reports", lambda *_args, **_kwargs: (tmp_path / "report.json", tmp_path / "report.md")
    )

    assert ev.main(["--no-cache"]) == 1
    assert ev.RECALL_SUSPECT_WARNING in capsys.readouterr().out


def test_dataset_coverage_and_new_question_review_status():
    rows = [
        json.loads(line)
        for line in ev.DATASET_PATH.read_text(encoding="utf-8").splitlines()
    ]
    assert len({row["id"] for row in rows}) == len(rows)
    assert len(rows) >= 50
    assert sum(row["lang"].casefold() == "en" for row in rows) >= 12
    assert sum(not row["answerable"] for row in rows) >= 10
    added_ids = {
        "q021", "q026", "q027", "q028", "q029",
        *(f"q{i:03d}" for i in range(41, 55)),
    }
    assert all(
        row.get("review_status") == "a_valider_humain"
        for row in rows
        if row["id"] in added_ids
    )


def test_answerable_pages_and_reference_keywords_exist_in_passage_fixture(
    provided_passages,
):
    questions = ev.load_dataset()
    passage_index = {}
    for passage in provided_passages:
        key = (passage["course"], passage["doc"], passage["page"])
        passage_index.setdefault(key, []).append(
            _normalize_evidence(passage["text"])
        )

    answerable_courses = set()
    for question in questions:
        if not question.answerable:
            continue
        answerable_courses.add(question.course)
        cited_text = []
        for page in question.expected_pages:
            page_text = passage_index.get(
                (question.course, question.expected_doc, page), []
            )
            assert page_text, (
                question.id,
                question.course,
                question.expected_doc,
                page,
            )
            cited_text.extend(page_text)
        reference = _normalize_evidence(question.reference_answer or "")
        evidence = " ".join(cited_text)
        assert question.reference_keywords
        for keyword in question.reference_keywords:
            normalized_keyword = _normalize_evidence(keyword)
            assert normalized_keyword in reference, (question.id, keyword)
            assert normalized_keyword in evidence, (question.id, keyword)

    assert {
        passage["course"] for passage in provided_passages
    } <= answerable_courses


def test_legacy_dataset_without_optional_metadata_still_loads(tmp_path):
    legacy = {
        "id": "legacy-1",
        "lang": "fr",
        "question": "Question historique ?",
        "expected_doc": "cours.pdf",
        "expected_pages": [1],
        "reference_answer": "Réponse",
        "answerable": True,
    }
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps(legacy), encoding="utf-8")

    question = ev.load_dataset(path)[0]

    assert question.course is None
    assert question.reference_keywords == ()
    assert question.review_status is None


def test_breakdowns_group_metrics_by_language_and_course():
    french = ev.EvalQuestion(
        "fr-1", "fr", "Question FR", "python.pdf", (1,), "Réponse", True,
        course="cours_python",
    )
    english = ev.EvalQuestion(
        "en-1", "en", "Question EN", None, (), None, False,
        course="chapter4",
    )
    outcomes = [
        {
            "id": "fr-1",
            "status": "evaluated",
            "recall_at_k": {"1": True, "3": True, "5": True},
            "latency_ms": 120,
            "citations": {"valid_citations": 1, "invalid_citation_count": 0},
            "judge": {"evaluated": True, "score": 0.8},
        },
        {"id": "en-1", "status": "refused", "latency_ms": 80},
    ]

    breakdowns = ev.calculate_breakdowns([french, english], outcomes)

    assert breakdowns["by_language"]["fr"]["recall_at_1"] == 1
    assert breakdowns["by_language"]["en"]["correct_refusal_rate"] == 1
    assert breakdowns["by_course"]["cours_python"]["faithfulness"] == 0.8
    assert breakdowns["by_course"]["chapter4"]["latency_ms"]["p50"] == 80


def test_write_reports_accepts_legacy_report_without_breakdowns(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    report = {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "total_questions": 1,
        "answerable_count": 1,
        "non_answerable_count": 0,
        "outcomes": {
            "answered": 1,
            "correct_refusals": 0,
            "false_refusals": 0,
            "false_acceptances": 0,
            "errors": 0,
        },
        "recall_at_1": 1.0,
        "recall_at_3": 1.0,
        "recall_at_5": 1.0,
        "recall_counts": {"at_1": 1, "at_3": 1, "at_5": 1},
        "latency_ms": {"p50": 10, "p95": 10},
        "latency_slo": {"max_latency_ms": 15000, "passed": True, "violations": []},
        "latency_samples": {"successful": 1, "errors": 0},
        "provider": "ollama",
        "model": "test",
        "embedding_model": "test",
        "threshold": 0.58,
        "top_k": 5,
        "run_config": {"collection_name": "test"},
        "answerable_denominators": {"including_errors": 1, "excluding_errors": 1},
    }

    _json_path, markdown_path = ev.write_reports(report, label="legacy")

    assert markdown_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert "## Résultats par langue" not in markdown_path.read_text(
        encoding="utf-8-sig"
    )


def test_eval_misses_reports_top5_false_refusals_and_false_acceptances():
    report = {
        "threshold": 0.58,
        "questions": [
            {
                "id": "miss-1",
                "answerable": True,
                "status": "evaluated",
                "question": "Où est la notion attendue ?",
                "expected_doc": "cours_python.pdf",
                "expected_pages": [34],
                "retrieved_hits": [
                    {"doc": "autre.pdf", "page": 5, "score": 0.72},
                    {"doc": "second.pdf", "page": 8, "score": 0.61},
                ],
            },
            {
                "id": "refusal-1",
                "answerable": True,
                "status": "refused",
                "question": "Pourquoi ce refus ?",
                "expected_doc": "cours_python.pdf",
                "expected_pages": [34],
                "retrieved_hits": [
                    {"doc": "cours_python.pdf", "page": "34", "score": 0.57},
                ],
            },
            {
                "id": "accept-1",
                "answerable": False,
                "status": "evaluated",
                "question": "Question sans support ?",
                "expected_doc": None,
                "expected_pages": [],
                "retrieved_hits": [],
            },
        ],
    }

    output = eval_misses.render_report(Path("rapport.json"), report)

    assert "miss-1 | Où est la notion attendue ?" in output
    assert "attendu : cours_python.pdf p.34" in output
    assert "autre.pdf p.5 score=0.720" in output
    assert "refusal-1 | Pourquoi ce refus ?" in output
    assert "meilleur score vectoriel : 0.570 (seuil : 0.580)" in output
    assert "accept-1 | Question sans support ?" in output
