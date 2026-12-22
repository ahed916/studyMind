"""Reproducible retrieval and RAG evaluation for StudyMind."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import chromadb

from app.config import settings
from app.ingestion import CHUNK_OVERLAP, CHUNK_SIZE
from app.llm import LLMClient
from app.schemas import RagAnswer
from core.embeddings import MODEL as EMBEDDING_MODEL
from core.rag import (
    DEFAULT_RETRIEVAL_THRESHOLD,
    NOT_FOUND_MESSAGE,
    NOT_FOUND_MESSAGE_EN,
    TOP_K,
    answer,
)
from core.vectorstore import CHROMA_PATH, COLLECTION_NAME, Hit, search


DATASET_PATH = BACKEND_DIR / "eval" / "dataset.jsonl"
RESULTS_DIR = BACKEND_DIR / "eval" / "results"
CACHE_PATH = BACKEND_DIR / "eval" / ".eval_cache.json"
DEFAULT_MAX_LATENCY_MS = 15_000.0
RECALL_SUSPECT_WARNING = (
    "recall suspect : vérifier le format doc/page du dataset"
)
_REFUSAL_MESSAGES = {NOT_FOUND_MESSAGE, NOT_FOUND_MESSAGE_EN}
_REQUIRED_FIELDS = {
    "id", "lang", "question", "expected_doc",
    "expected_pages", "reference_answer", "answerable",
}
_OPTIONAL_FIELDS = {"course", "reference_keywords", "review_status"}


def _is_refusal(text: str) -> bool:
    return text in _REFUSAL_MESSAGES


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    lang: str
    question: str
    expected_doc: str | None
    expected_pages: tuple[int, ...]
    reference_answer: str | None
    answerable: bool
    course: str | None = None
    reference_keywords: tuple[str, ...] = ()
    review_status: str | None = None


class JsonCache:
    """Small persistent JSON cache keyed by SHA-256 fingerprints."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self.data: dict[str, dict[str, Any]] = {}
        if enabled:
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
                return
            if isinstance(loaded, dict):
                self.data = {
                    namespace: items
                    for namespace, items in loaded.items()
                    if isinstance(namespace, str) and isinstance(items, dict)
                }

    def get(self, namespace: str, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        item = self.data.get(namespace, {}).get(key)
        return item if isinstance(item, dict) else None

    def put(self, namespace: str, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.data.setdefault(namespace, {})[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(
                    json.dumps(self.data, ensure_ascii=False, sort_keys=True)
                )
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass


def load_dataset(path: Path = DATASET_PATH) -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"Empty JSONL line at {path}:{line_number}.")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc.msg}.") from exc
            if (
                not isinstance(record, dict)
                or not _REQUIRED_FIELDS <= set(record)
                or set(record) - _REQUIRED_FIELDS - _OPTIONAL_FIELDS
            ):
                raise ValueError(f"Unexpected fields at {path}:{line_number}.")
            item = _validate_record(record, path, line_number)
            if item.id in seen:
                raise ValueError(f"Duplicate question id {item.id!r}.")
            seen.add(item.id)
            questions.append(item)
    return questions


def _validate_record(record: dict[str, Any], path: Path, line_number: int) -> EvalQuestion:
    if not all(isinstance(record[key], str) and record[key] for key in ("id", "lang", "question")):
        raise ValueError(f"Invalid text field at {path}:{line_number}.")
    pages = record["expected_pages"]
    answerable = record["answerable"]
    if not isinstance(answerable, bool):
        raise ValueError(f"Invalid answerable flag at {path}:{line_number}.")
    if not isinstance(pages, list) or any(
        isinstance(page, bool) or not isinstance(page, int) or page < 1
        for page in pages
    ):
        raise ValueError(f"Invalid expected_pages at {path}:{line_number}.")
    if answerable:
        if not isinstance(record["expected_doc"], str) or not pages:
            raise ValueError(f"Answerable record lacks references at {path}:{line_number}.")
        if not isinstance(record["reference_answer"], str) or not record["reference_answer"].strip():
            raise ValueError(f"Answerable record lacks a reference answer at {path}:{line_number}.")
    elif record["expected_doc"] is not None or pages or record["reference_answer"] not in (None, ""):
        raise ValueError(f"Non-answerable record has references at {path}:{line_number}.")
    course = record.get("course")
    if course is not None and (not isinstance(course, str) or not course.strip()):
        raise ValueError(f"Invalid course at {path}:{line_number}.")
    reference_keywords = record.get("reference_keywords", [])
    if not isinstance(reference_keywords, list) or any(
        not isinstance(keyword, str) or not keyword.strip()
        for keyword in reference_keywords
    ):
        raise ValueError(f"Invalid reference_keywords at {path}:{line_number}.")
    if answerable and "reference_keywords" in record and not reference_keywords:
        raise ValueError(f"Empty reference_keywords at {path}:{line_number}.")
    review_status = record.get("review_status")
    if review_status is not None and (
        not isinstance(review_status, str) or not review_status.strip()
    ):
        raise ValueError(f"Invalid review_status at {path}:{line_number}.")
    return EvalQuestion(
        id=record["id"], lang=record["lang"], question=record["question"],
        expected_doc=record["expected_doc"] if isinstance(record["expected_doc"], str) else None,
        expected_pages=tuple(pages),
        reference_answer=record["reference_answer"] if isinstance(record["reference_answer"], str) else None,
        answerable=answerable,
        course=course,
        reference_keywords=tuple(reference_keywords),
        review_status=review_status,
    )


def dataset_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provider_model(settings_obj: Any) -> tuple[str, str]:
    provider = settings_obj.llm_provider
    config = getattr(settings_obj, provider)
    model = getattr(config, "model", "unknown")
    return provider, str(model)


def response_cache_key(question: EvalQuestion, provider: str, model: str, fingerprint: str) -> str:
    threshold = settings.retrieval_threshold
    if threshold is None:
        threshold = DEFAULT_RETRIEVAL_THRESHOLD
    payload = {
        "question": question.question,
        "question_id": question.id,
        "provider": provider,
        "model": model,
        "top_k": TOP_K,
        "threshold": threshold,
        "embedding_model": EMBEDDING_MODEL,
        "dataset": fingerprint,
        "collection": COLLECTION_NAME,
        "course": question.course,
        "hybrid_search_enabled": settings.hybrid_search_enabled,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def calculate_recall(hits: Sequence[Hit], question: EvalQuestion, k: int) -> bool:
    return any(
        hit.chunk.source == question.expected_doc
        and hit.chunk.page_number in question.expected_pages
        and (
            question.course is None
            or getattr(hit.chunk, "course_name", None) == question.course
        )
        for hit in list(hits)[:k]
    )


def calculate_percent(value: int, denominator: int) -> float:
    return value / denominator if denominator else 0.0


def calculate_correct_refusals(results: Sequence[tuple[EvalQuestion, RagAnswer]]) -> tuple[int, int, float]:
    """Count exact refusals only among non-answerable questions."""
    non_answerable = [(question, result) for question, result in results if not question.answerable]
    correct = sum(_is_refusal(result.answer) for _question, result in non_answerable)
    total = len(non_answerable)
    return correct, total, calculate_percent(correct, total)


def calculate_false_refusals(results: Sequence[tuple[EvalQuestion, RagAnswer]]) -> tuple[int, int, float]:
    """Count refusals among answerable questions."""
    answerable = [(question, result) for question, result in results if question.answerable]
    incorrect = sum(_is_refusal(result.answer) for _question, result in answerable)
    total = len(answerable)
    return incorrect, total, calculate_percent(incorrect, total)


def calculate_latency(values: Sequence[float]) -> dict[str, float | None]:
    """Calculate p50/p95 as linear-interpolated percentiles (inclusive method)."""
    if not values:
        return {"mean": None, "p50": None, "p95": None, "min": None, "max": None}
    ordered = sorted(values)
    def percentile(p: float) -> float:
        rank = (len(ordered) - 1) * p
        low = int(rank)
        high = min(low + 1, len(ordered) - 1)
        fraction = rank - low
        return ordered[low] * (1 - fraction) + ordered[high] * fraction
    return {
        "mean": statistics.fmean(values),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "min": min(values),
        "max": max(values),
    }


def calculate_breakdowns(
    questions: Sequence[EvalQuestion],
    outcomes: Sequence[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate the same metrics by question language and expected course."""
    outcome_by_id = {item["id"]: item for item in outcomes}

    def summarize(items: list[tuple[EvalQuestion, dict[str, Any]]]) -> dict[str, Any]:
        answerable = [
            outcome for question, outcome in items if question.answerable
        ]
        non_answerable = [
            outcome for question, outcome in items if not question.answerable
        ]
        completed_answerable = [
            outcome for outcome in answerable if outcome.get("status") != "error"
        ]
        citation_results = [
            outcome["citations"]
            for _question, outcome in items
            if isinstance(outcome.get("citations"), dict)
        ]
        judge_scores = [
            float(outcome["judge"]["score"])
            for _question, outcome in items
            if isinstance(outcome.get("judge"), dict)
            and outcome["judge"].get("evaluated") is True
        ]
        latencies = [
            float(outcome["latency_ms"])
            for _question, outcome in items
            if isinstance(outcome.get("latency_ms"), (int, float))
        ]
        valid_citations = sum(
            result.get("valid_citations", 0) for result in citation_results
        )
        citation_checks = valid_citations + sum(
            result.get("invalid_citation_count", 0)
            for result in citation_results
        )
        correct_refusals = sum(
            item.get("status") == "refused" for item in non_answerable
        )
        false_refusals = sum(
            item.get("status") == "refused" for item in completed_answerable
        )
        return {
            "questions": len(items),
            "answerable": len(answerable),
            "non_answerable": len(non_answerable),
            "recall_at_1": calculate_percent(
                sum(item.get("recall_at_k", {}).get("1", False) for item in answerable),
                len(answerable),
            ),
            "recall_at_3": calculate_percent(
                sum(item.get("recall_at_k", {}).get("3", False) for item in answerable),
                len(answerable),
            ),
            "recall_at_5": calculate_percent(
                sum(item.get("recall_at_k", {}).get("5", False) for item in answerable),
                len(answerable),
            ),
            "correct_refusals": correct_refusals,
            "correct_refusal_total": len(non_answerable),
            "correct_refusal_rate": calculate_percent(
                correct_refusals, len(non_answerable)
            ),
            "false_refusals": false_refusals,
            "false_refusal_total": len(completed_answerable),
            "false_refusal_rate": calculate_percent(
                false_refusals, len(completed_answerable)
            ),
            "valid_citations": valid_citations,
            "citation_checks": citation_checks,
            "citation_valid_rate": calculate_percent(
                valid_citations, citation_checks
            ),
            "faithfulness": (
                statistics.fmean(judge_scores) if judge_scores else None
            ),
            "faithfulness_evaluated": len(judge_scores),
            "latency_ms": calculate_latency(latencies),
            "latency_samples": len(latencies),
        }

    breakdowns: dict[str, dict[str, dict[str, Any]]] = {}
    for dimension in ("lang", "course"):
        groups: dict[str, list[tuple[EvalQuestion, dict[str, Any]]]] = {}
        for question in questions:
            label = getattr(question, dimension) or "unspecified"
            groups.setdefault(label, []).append(
                (question, outcome_by_id.get(question.id, {"id": question.id}))
            )
        breakdowns["by_language" if dimension == "lang" else "by_course"] = {
            label: summarize(items)
            for label, items in sorted(groups.items())
        }
    return breakdowns


def validate_citations(result: RagAnswer, hits: Sequence[Hit]) -> dict[str, Any]:
    retrieved = {
        (hit.chunk.source, hit.chunk.page_number, hit.chunk.id): hit
        for hit in hits
    }
    invalid: list[dict[str, Any]] = []
    cited_numbers = [
        int(number) for number in re.findall(r"\[(\d+)\]", result.answer)
    ]
    invalid_numbers = [
        number for number in cited_numbers if number < 1 or number > len(hits)
    ]
    valid_count = 0
    for citation in result.citations:
        key = (citation.doc, citation.page, citation.chunk_id)
        if key not in retrieved:
            invalid.append({
                "doc": citation.doc, "page": citation.page,
                "chunk_id": citation.chunk_id,
            })
        else:
            valid_count += 1
    return {
        "response_cites": bool(result.citations),
        "valid_citations": valid_count,
        "invalid_citations": invalid,
        "invalid_citation_count": len(invalid),
        "cited_numbers": cited_numbers,
        "invalid_citation_numbers": invalid_numbers,
        "invalid_citation_number_count": len(invalid_numbers),
        "refusal": _is_refusal(result.answer),
        "uncited_flag": result.uncited,
        "no_citation": not result.citations,
    }


def parse_judge_json(text: str) -> dict[str, Any]:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError("Le juge n'a pas retourné du JSON valide.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Le JSON du juge doit être un objet.")
    supported = payload.get("supported_claims")
    unsupported = payload.get("unsupported_claims")
    score = payload.get("score")
    if not isinstance(supported, list) or not all(isinstance(item, str) for item in supported):
        raise ValueError("supported_claims doit être une liste de chaînes.")
    if not isinstance(unsupported, list) or not all(isinstance(item, str) for item in unsupported):
        raise ValueError("unsupported_claims doit être une liste de chaînes.")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
        raise ValueError("score doit être un nombre entre 0 et 1.")
    return {
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "score": float(score),
    }


def run_judge(
    question: EvalQuestion,
    result: RagAnswer,
    hits: Sequence[Hit],
    cache: JsonCache,
    cache_key: str,
    judge_enabled: bool,
    request_events: list[dict[str, Any]] | None = None,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if not judge_enabled:
        return {"evaluated": False, "reason": "disabled"}
    if _is_refusal(result.answer):
        return {"evaluated": False, "reason": "refusal"}
    cached = cache.get("judge", cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    passages = "\n\n".join(
        f"[{number}] {hit.chunk.source}, p. {hit.chunk.page_number}: {hit.chunk.content}"
        for number, hit in enumerate(hits, start=1)
    )
    references = [
        {"doc": item.doc, "page": item.page, "chunk_id": item.chunk_id}
        for item in result.citations
    ]
    prompt = (
        "Tu es un juge factuel strict. Réponds uniquement avec un objet JSON valide "
        "ayant exactement les clés supported_claims, unsupported_claims et score.\n\n"
        f"Question: {question.question}\n\nPassages récupérés:\n{passages}\n\n"
        f"Réponse générée:\n{result.answer}\n\nRéférences associées:\n"
        f"{json.dumps(references, ensure_ascii=False)}\n\n"
        "Un score de 1 signifie que toutes les affirmations sont étayées par les passages."
    )
    try:
        judge = (
            LLMClient(provider="ollama")
            if request_events is None and event_callback is None
            else LLMClient(
                provider="ollama",
                event_callback=event_callback or request_events.append,
            )
        )
        judge_response = judge.generate(
            prompt=prompt,
            system_prompt="You are a strict factual consistency judge.",
            temperature=0.0,
        )
        parsed = parse_judge_json(judge_response)
        output = {**parsed, "evaluated": True, "cached": False}
        cache.put("judge", cache_key, output)
        return output
    except Exception as exc:
        return {"evaluated": False, "reason": "error", "error": str(exc), "cached": False}


def rag_response(
    question: EvalQuestion,
    cache: JsonCache,
    cache_key: str,
    request_events: list[dict[str, Any]] | None = None,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[RagAnswer, bool, Exception | None]:
    cached = cache.get("responses", cache_key)
    if cached is not None:
        citations = [
            {"doc": item["doc"], "course": item["course"], "page": item["page"],
             "chunk_id": item["chunk_id"], "score": item["score"]}
            for item in cached["citations"]
        ]
        try:
            result = RagAnswer(
                answer=cached["answer"], citations=citations,
                found=cached["found"], uncited=cached["uncited"],
                latency_ms=cached["latency_ms"],
            )
            return result, True, None
        except Exception as exc:
            cache.data.setdefault("responses", {}).pop(cache_key, None)
    try:
        result = (
            answer(question.question, k=TOP_K)
            if request_events is None and event_callback is None
            else answer(
                question.question,
                k=TOP_K,
                event_callback=event_callback or request_events.append,
            )
        )
        payload = {
            "answer": result.answer,
            "citations": [item.model_dump() for item in result.citations],
            "found": result.found,
            "uncited": result.uncited,
            "latency_ms": result.latency_ms,
        }
        cache.put("responses", cache_key, payload)
        return result, False, None
    except Exception as exc:
        return RagAnswer(answer="", citations=[], found=False, uncited=False, latency_ms=0.0), False, exc


def write_reports(
    report: dict[str, Any],
    label: str = "eval",
) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.fromisoformat(report["timestamp"])
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "-", label).strip("-_") or "eval"
    stem = timestamp.strftime("%Y-%m-%d_%H%M%S") + f"_{safe_label}"
    json_path = RESULTS_DIR / f"{stem}.json"
    md_path = RESULTS_DIR / f"{stem}.md"
    suffix = 1
    while json_path.exists() or md_path.exists():
        json_path = RESULTS_DIR / f"{stem}_{suffix}.json"
        md_path = RESULTS_DIR / f"{stem}_{suffix}.md"
        suffix += 1

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    outcomes = report["outcomes"]
    def format_latency(value: float | None) -> str:
        return f"{value:.1f}" if value is not None else "n/a"

    md = [
        f"# Évaluation RAG — {timestamp.date().isoformat()}",
        "",
        f"Générée le {report['timestamp']}",
        "",
        "| Métrique | Résultat |",
        "|---|---:|",
        f"| Questions | {report['total_questions']} ({report['answerable_count']} répondables, {report['non_answerable_count']} non répondables) |",
        f"| Réponses générées | {outcomes['answered']} |",
        f"| Refus corrects | {outcomes['correct_refusals']} |",
        f"| Faux refus | {outcomes['false_refusals']} |",
        f"| Fausses acceptations | {outcomes['false_acceptances']} |",
        f"| Erreurs | {outcomes['errors']} |",
        f"| Recall@1 | {report['recall_at_1']:.2%} ({report['recall_counts']['at_1']}/{report['answerable_count']}) |",
        f"| Recall@3 | {report['recall_at_3']:.2%} ({report['recall_counts']['at_3']}/{report['answerable_count']}) |",
        f"| Recall@5 | {report['recall_at_5']:.2%} ({report['recall_counts']['at_5']}/{report['answerable_count']}) |",
        f"| Latence p50 / p95 | {format_latency(report['latency_ms']['p50'])} / {format_latency(report['latency_ms']['p95'])} ms |",
        f"| SLO latence <= {report['latency_slo']['max_latency_ms']:.0f} ms | {'PASS' if report['latency_slo']['passed'] else 'FAIL'} ({len(report['latency_slo']['violations'])} dépassement(s)) |",
        f"| Échantillons latence réussie / erreurs | {report['latency_samples']['successful']} / {report['latency_samples']['errors']} |",
        "",
        "## Configuration",
        "",
        f"- Provider / modèle : `{report['provider']}` / `{report['model']}`",
        f"- Embeddings : `{report['embedding_model']}`",
        f"- Seuil / TOP_K : `{report['threshold']:.4f}` / `{report['top_k']}`",
        f"- Collection : `{report['run_config']['collection_name']}`",
        "",
    ]
    warnings = report.get("warnings", [])
    if warnings:
        md.extend(["## Avertissements", ""])
        md.extend(f"- {warning}" for warning in warnings)
        md.append("")
    breakdowns = report.get("breakdowns", {})
    if isinstance(breakdowns, dict):
        for key, title in (
            ("by_language", "par langue"),
            ("by_course", "par cours"),
        ):
            groups = breakdowns.get(key)
            if not isinstance(groups, dict) or not groups:
                continue
            md.extend([
                f"## Résultats {title}",
                "",
                "| Groupe | Recall@1 | Recall@3 | Recall@5 | Refus corrects | Faux refus | Citations valides | Fidélité | Latence p50 / p95 (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for label, metrics in sorted(groups.items()):
                latency = metrics.get("latency_ms", {})
                fidelity = metrics.get("faithfulness")
                fidelity_text = f"{fidelity:.2%}" if fidelity is not None else "n/a"
                citations_text = (
                    f"{metrics.get('valid_citations', 0)}/"
                    f"{metrics.get('citation_checks', 0)} "
                    f"({metrics.get('citation_valid_rate', 0.0):.2%})"
                )
                correct_refusals_text = (
                    f"{metrics.get('correct_refusals', 0)}/"
                    f"{metrics.get('correct_refusal_total', 0)} "
                    f"({metrics.get('correct_refusal_rate', 0.0):.2%})"
                )
                false_refusals_text = (
                    f"{metrics.get('false_refusals', 0)}/"
                    f"{metrics.get('false_refusal_total', 0)} "
                    f"({metrics.get('false_refusal_rate', 0.0):.2%})"
                )
                md.append(
                    f"| {label} | {metrics.get('recall_at_1', 0.0):.2%} | "
                    f"{metrics.get('recall_at_3', 0.0):.2%} | "
                    f"{metrics.get('recall_at_5', 0.0):.2%} | "
                    f"{correct_refusals_text} | "
                    f"{false_refusals_text} | {citations_text} | "
                    f"{fidelity_text} | "
                    f"{format_latency(latency.get('p50'))} / "
                    f"{format_latency(latency.get('p95'))} |"
                )
            md.append("")
    md.extend([
        "## Dénominateurs",
        "",
        f"- Répondables avec erreurs incluses : {report['answerable_denominators']['including_errors']}",
        f"- Répondables sans erreurs : {report['answerable_denominators']['excluding_errors']}",
        "- Les erreurs ne sont pas classées comme réponses ni comme refus.",
        "",
    ])
    md_path.write_text("\n".join(md), encoding="utf-8-sig")
    return json_path, md_path


def build_run_config(dataset_path: Path, judge_enabled: bool) -> dict[str, Any]:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)
    records = collection.get(include=["metadatas"])
    grouped: dict[str, dict[str, Any]] = {}
    for metadata in records["metadatas"] or []:
        source = str(metadata["source"])
        document = grouped.setdefault(
            source,
            {"source": source, "chunks": 0, "pages": set()},
        )
        document["chunks"] += 1
        document["pages"].add(int(metadata["page_number"]))
    documents = [
        {
            "source": entry["source"],
            "chunks": entry["chunks"],
            "pages": len(entry["pages"]),
        }
        for entry in sorted(grouped.values(), key=lambda item: item["source"])
    ]
    try:
        git = subprocess.run(
            ["git", "-C", str(BACKEND_DIR.parent), "rev-parse", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
        git_commit = git.stdout.strip() if git.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        git_commit = None

    return {
        "collection_name": COLLECTION_NAME,
        "chunk_count": collection.count(),
        "documents_indexed": documents,
        "chunk_size": collection.metadata.get("chunk_size"),
        "chunk_overlap": collection.metadata.get("chunk_overlap"),
        "ingestion_defaults": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        },
        "embedding_model": EMBEDDING_MODEL,
        "llm_provider": settings.llm_provider,
        "llm_model": provider_model(settings)[1],
        "top_k": TOP_K,
        "threshold": (
            settings.retrieval_threshold
            if settings.retrieval_threshold is not None
            else DEFAULT_RETRIEVAL_THRESHOLD
        ),
        "dataset_sha256": dataset_fingerprint(dataset_path),
        "judge_enabled": judge_enabled,
        "hybrid_search_enabled": bool(settings.hybrid_search_enabled),
        "git_commit": git_commit,
    }


def run_evaluation(
    dataset_path: Path,
    limit: int | None,
    sleep_seconds: float,
    judge_enabled: bool,
    no_cache: bool,
    max_latency_ms: float = DEFAULT_MAX_LATENCY_MS,
) -> dict[str, Any]:
    if max_latency_ms <= 0:
        raise ValueError("--max-latency-ms must be greater than zero.")
    questions = load_dataset(dataset_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1.")
        questions = questions[:limit]
    fingerprint = dataset_fingerprint(dataset_path)
    provider, model = provider_model(settings)
    threshold = settings.retrieval_threshold if settings.retrieval_threshold is not None else DEFAULT_RETRIEVAL_THRESHOLD
    cache = JsonCache(CACHE_PATH, enabled=not no_cache)
    successful_latencies: list[float] = []
    error_latencies: list[float] = []
    recall_hits: dict[int, list[bool]] = {1: [], 3: [], 5: []}
    answerable_count = sum(item.answerable for item in questions)
    non_answerable_count = len(questions) - answerable_count
    citation_results: list[dict[str, Any]] = []
    judge_results: list[dict[str, Any]] = []
    individual: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    judge_errors: list[dict[str, Any]] = []
    latency_violations: list[dict[str, Any]] = []
    cache_hits = 0
    computed = 0

    for index, question in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {question.id}: {question.question}")
        response_key = response_cache_key(question, provider, model, fingerprint)
        question_result: dict[str, Any] = {
            "id": question.id,
            "lang": question.lang,
            "course": question.course,
            "answerable": question.answerable,
            "expected_doc": question.expected_doc,
            "expected_pages": list(question.expected_pages),
            "recall_at_k": {},
            "retrieved_hits": [],
            "raw_model_output": None,
            "final_answer_text": None,
            "done_reason": None,
            "eval_count": None,
            "status": "error",
            "request_events": [],
        }
        retrieval_started = time.perf_counter()
        try:
            hits = search(question.question, TOP_K)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - retrieval_started) * 1000.0
            error = {
                "id": question.id,
                "stage": "retrieval",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            errors.append(error)
            error_latencies.append(elapsed_ms)
            question_result.update({
                "stage": "retrieval",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "error_latency_ms": round(elapsed_ms, 3),
            })
            individual.append(question_result)
            if question.answerable:
                for k in (1, 3, 5):
                    recall_hits[k].append(False)
                question_result["recall_at_k"] = {
                    str(k): False for k in (1, 3, 5)
                }
            continue

        question_result["retrieved_hits"] = [
            {
                "doc": hit.chunk.source,
                "page": hit.chunk.page_number,
                "score": hit.score,
            }
            for hit in hits
        ]

        if question.answerable:
            for k in (1, 3, 5):
                recall_hit = calculate_recall(hits, question, k)
                recall_hits[k].append(recall_hit)
                question_result["recall_at_k"][str(k)] = recall_hit

        started = time.perf_counter()
        request_events: list[dict[str, Any]] = []

        def record_request_event(event: dict[str, Any]) -> None:
            stored_event = dict(event)
            raw_output = stored_event.pop("raw_model_output", None)
            if raw_output is not None and question_result["raw_model_output"] is None:
                question_result["raw_model_output"] = raw_output
            if (
                stored_event.get("type") == "http_success"
                and question_result["done_reason"] is None
            ):
                question_result["done_reason"] = stored_event.get("done_reason")
                question_result["eval_count"] = stored_event.get("eval_count")
            request_events.append(stored_event)

        result, was_cached, response_error = rag_response(
            question,
            cache,
            response_key,
            request_events=request_events,
            event_callback=record_request_event,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if was_cached:
            cache_hits += 1
        else:
            computed += 1
        question_result["request_events"] = request_events
        if response_error is not None:
            error = {
                "id": question.id,
                "stage": "answer",
                "error_type": type(response_error).__name__,
                "message": str(response_error),
                "latency_ms": round(elapsed_ms, 3),
                "request_events": request_events,
            }
            errors.append(error)
            error_latencies.append(elapsed_ms)
            question_result.update({
                "stage": "answer",
                "error_type": type(response_error).__name__,
                "error_message": str(response_error),
                "error_latency_ms": round(elapsed_ms, 3),
                "cached": was_cached,
            })
        else:
            refused = _is_refusal(result.answer)
            question_result.update({
                "status": "refused" if refused else "evaluated",
                "refused": refused,
                "cached": was_cached,
                "latency_ms": round(result.latency_ms, 3),
                "final_answer_text": result.answer,
            })
            successful_latencies.append(result.latency_ms)
            if result.latency_ms > max_latency_ms:
                latency_violations.append({
                    "id": question.id,
                    "latency_ms": result.latency_ms,
                    "limit_ms": max_latency_ms,
                })

            citations = validate_citations(result, hits)
            citation_results.append({"id": question.id, **citations})
            judge = run_judge(
                question,
                result,
                hits,
                cache,
                response_key,
                judge_enabled,
                request_events=request_events,
                event_callback=record_request_event,
            )
            if judge["evaluated"]:
                judge_results.append({"id": question.id, **judge})
            elif judge.get("reason") == "error":
                judge_errors.append({
                    "id": question.id,
                    "error_type": "JudgeError",
                    "message": judge["error"],
                })
            question_result["citations"] = citations
            question_result["judge"] = judge
        individual.append(question_result)

        if sleep_seconds > 0 and not was_cached:
            time.sleep(sleep_seconds)

    at_1 = sum(recall_hits[1])
    at_3 = sum(recall_hits[3])
    at_5 = sum(recall_hits[5])
    valid_citation_count = sum(
        item["valid_citations"] for item in citation_results
    )
    warnings = (
        [RECALL_SUSPECT_WARNING]
        if answerable_count > 0 and at_5 == 0 and valid_citation_count > 0
        else []
    )
    judge_evaluated = sum(1 for item in judge_results if item["evaluated"])
    judge_scores = [item["score"] for item in judge_results]
    answered = sum(
        item["answerable"] and item["status"] == "evaluated"
        for item in individual
    )
    correct_refusals = sum(
        not item["answerable"] and item["status"] == "refused"
        for item in individual
    )
    false_refusals = sum(
        item["answerable"] and item["status"] == "refused"
        for item in individual
    )
    false_acceptances = sum(
        not item["answerable"] and item["status"] == "evaluated"
        for item in individual
    )
    answerable_errors = sum(
        item["answerable"] and item["status"] == "error"
        for item in individual
    )
    non_answerable_errors = sum(
        not item["answerable"] and item["status"] == "error"
        for item in individual
    )
    answerable_without_errors = answerable_count - answerable_errors
    non_answerable_without_errors = non_answerable_count - non_answerable_errors
    report = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_path": str(dataset_path),
        "dataset_fingerprint": fingerprint,
        "provider": provider,
        "model": model,
        "embedding_model": EMBEDDING_MODEL,
        "threshold": threshold,
        "top_k": TOP_K,
        "total_questions": len(questions),
        "answerable_count": answerable_count,
        "non_answerable_count": non_answerable_count,
        "recall_at_1": calculate_percent(at_1, answerable_count),
        "recall_at_3": calculate_percent(at_3, answerable_count),
        "recall_at_5": calculate_percent(at_5, answerable_count),
        "recall_counts": {"at_1": at_1, "at_3": at_3, "at_5": at_5},
        "warnings": warnings,
        "correct_refusals": {
            "correct": correct_refusals,
            "total": non_answerable_count,
            "rate": calculate_percent(correct_refusals, non_answerable_count),
        },
        "false_refusals": {
            "incorrect": false_refusals,
            "total": answerable_without_errors,
            "denominator_including_errors": answerable_count,
            "errors_excluded": answerable_errors,
            "rate": calculate_percent(false_refusals, answerable_without_errors),
        },
        "latency_ms": calculate_latency(successful_latencies),
        "latency_samples": {
            "successful": len(successful_latencies),
            "errors": len(error_latencies),
            "cached_included": cache_hits,
        },
        "error_latency_ms": calculate_latency(error_latencies),
        "latency_method": "Stored successful answer() latency including cache replays; errors reported separately; p50/p95 use linear interpolation",
        "latency_slo": {
            "max_latency_ms": max_latency_ms,
            "violations": latency_violations,
            "passed": not latency_violations,
        },
        "citations": {
            "responses_checked": len(citation_results),
            "valid_citations": sum(item["valid_citations"] for item in citation_results),
            "invalid_citation_count": sum(item["invalid_citation_count"] for item in citation_results),
            "invalid_citation_number_count": sum(
                item["invalid_citation_number_count"] for item in citation_results
            ),
            "cited_number_count": sum(
                len(item["cited_numbers"]) for item in citation_results
            ),
            "responses_without_citation": sum(item["no_citation"] for item in citation_results),
            "substantive_responses": sum(
                not item["refusal"] for item in citation_results
            ),
            "substantive_responses_with_citation": sum(
                not item["refusal"] and item["response_cites"]
                for item in citation_results
            ),
            "substantive_responses_without_citation": sum(
                not item["refusal"] and item["no_citation"]
                for item in citation_results
            ),
            "results": citation_results,
        },
        "judge_llm": {
            "enabled": judge_enabled,
            "evaluated": judge_evaluated,
            "not_evaluated": len(questions) - judge_evaluated,
            "mean_score": statistics.fmean(judge_scores) if judge_scores else None,
            "results": judge_results,
        },
        "outcomes": {
            "answered": answered,
            "correct_refusals": correct_refusals,
            "false_refusals": false_refusals,
            "false_acceptances": false_acceptances,
            "errors": len(errors),
            "judge_errors": len(judge_errors),
        },
        "answerable_denominators": {
            "including_errors": answerable_count,
            "excluding_errors": answerable_without_errors,
            "errors": answerable_errors,
        },
        "non_answerable_denominators": {
            "including_errors": non_answerable_count,
            "excluding_errors": non_answerable_without_errors,
            "errors": non_answerable_errors,
        },
        "cache": {"hits": cache_hits, "computed": computed, "path": str(CACHE_PATH)},
        "errors": errors,
        "judge_errors": judge_errors,
        "questions": individual,
        "breakdowns": calculate_breakdowns(questions, individual),
        "run_config": build_run_config(dataset_path, judge_enabled),
    }
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Évaluer complètement le RAG StudyMind.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sleep", dest="sleep_seconds", type=float, default=0.0)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument(
        "--max-latency-ms",
        type=float,
        default=DEFAULT_MAX_LATENCY_MS,
        help="Fail the evaluation if any successful answer exceeds this latency.",
    )
    parser.add_argument("--label", default="eval")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    dataset_path = args.dataset if args.dataset.is_absolute() else BACKEND_DIR / args.dataset
    report = run_evaluation(
        dataset_path=dataset_path,
        limit=args.limit,
        sleep_seconds=args.sleep_seconds,
        judge_enabled=not args.no_judge,
        no_cache=args.no_cache,
        max_latency_ms=args.max_latency_ms,
    )
    json_path, md_path = write_reports(report, label=args.label)
    print(json.dumps({
        "questions": report["total_questions"],
        "cache_hits": report["cache"]["hits"],
        "computed": report["cache"]["computed"],
        "json": str(json_path),
        "markdown": str(md_path),
        "latency_slo_passed": report["latency_slo"]["passed"],
        "latency_violations": len(report["latency_slo"]["violations"]),
        "warnings": report.get("warnings", []),
    }, ensure_ascii=False, indent=2))
    return (
        0
        if report["latency_slo"]["passed"] and not report.get("warnings")
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
