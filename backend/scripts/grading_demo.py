"""Run the hand-written J9 answer-grading cases against the configured model."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from core import db
from core.grading import grade_answer


CASES_PATH = BACKEND_DIR / "eval" / "grading_cases.jsonl"
RESULTS_DIR = BACKEND_DIR / "eval" / "results" / "J9"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _unique_timestamp(label: str) -> str:
    timestamp = _timestamp()
    suffix = 1
    while (
        (RESULTS_DIR / f"{timestamp}_{label}.json").exists()
        or (RESULTS_DIR / f"manual_check_{timestamp}.md").exists()
    ):
        timestamp = f"{_timestamp()}_{suffix:02d}"
        suffix += 1
    return timestamp


def _model_name() -> str:
    provider = settings.llm_provider
    return getattr(settings, provider).model


def _load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        required = {
            "case_id",
            "category",
            "question",
            "student_answer",
            "quiz_question_id",
            "source_doc",
            "source_page",
            "chunk_id",
            "expected_score_band",
        }
        if not isinstance(case, dict) or not required.issubset(case):
            raise ValueError(f"{path}:{line_number}: missing required case fields.")
        if case["case_id"] in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate case_id.")
        seen_ids.add(case["case_id"])
        band = case["expected_score_band"]
        if (
            not isinstance(band, dict)
            or not isinstance(band.get("min"), (int, float))
            or not isinstance(band.get("max"), (int, float))
            or band["min"] > band["max"]
        ):
            raise ValueError(f"{path}:{line_number}: invalid expected score band.")
        stored = (
            db.get_quiz_question(
                case["quiz_question_id"],
                db_path=settings.eval_database_path,
            )
            if case.get("quiz_question_id")
            else None
        )
        if stored is None:
            stored = db.get_quiz_question_by_source(
                case["question"],
                case["chunk_id"],
                db_path=settings.eval_database_path,
            )
        if stored is None:
            raise ValueError(
                f"No stored quiz question matches {case['question']!r} "
                f"and chunk {case['chunk_id']!r}; run "
                "scripts\\prepare_grading_cases.py first."
            )
        if (
            stored["question"] != case["question"]
            or stored["source_doc"] != case["source_doc"]
            or stored["source_page"] != case["source_page"]
            or stored["chunk_id"] != case["chunk_id"]
        ):
            raise ValueError(
                f"{path}:{line_number}: case provenance differs from SQLite."
            )
        case["_passage_text"] = stored["passage_text"]
        case["quiz_question_id"] = stored["id"]
        cases.append(case)
    if not cases:
        raise ValueError(f"No grading cases found in {path}.")
    return cases


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return ordered[index]


def _table_text(value: str) -> str:
    return value.replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def _is_in_band(case: dict[str, Any]) -> bool:
    grade = case["_grade"]
    band = case["expected_score_band"]
    return (
        grade.status in {"graded", "empty"}
        and grade.score is not None
        and band["min"] <= grade.score <= band["max"]
    )


def _manual_check(path: Path, cases: list[dict[str, Any]]) -> None:
    lines = [
        "# J9 grading manual check",
        "",
        "Review each score, quote, and feedback against the exact stored passage.",
        "",
    ]
    for case in cases:
        grade = case["_grade"]
        score_text = (
            "ERROR (no grade)"
            if grade.status == "error" or grade.score is None
            else f"{grade.score:g}/10"
        )
        labels_text = "; ".join(
            f"{point.status}: {_table_text(point.point)} "
            f"(student span: {_table_text(point.student_span) or 'none'})"
            for point in grade.point_assessments
        ) or "(none)"
        lines.extend(
            [
                f"## {case['case_id']} — {case['category']}",
                "",
                f"**Question:** {_table_text(case['question'])}",
                "",
                f"**Student answer:** {_table_text(case['student_answer']) or '(empty)'}",
                "",
                f"**Passage excerpt:** {_table_text(case['_passage_text'][:700])}",
                "",
                f"**Final rubric score:** {score_text}",
                "",
                f"**Verified labels:** {labels_text}",
                "",
                f"**Labels downgraded:** {grade.labels_downgraded} "
                f"({_table_text(', '.join(grade.downgraded_labels)) or 'none'})",
                "",
                f"**Quote:** {_table_text(grade.quote) or '(none)'}",
                "",
                f"**Feedback:** {_table_text(grade.feedback) or '(none)'}",
                "",
                "**Manual review:** [ ] OK / [ ] not OK",
                "",
            ]
        )
    with path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines))


def _summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    categories: dict[str, list[dict[str, Any]]] = {}
    done_reasons: Counter[str] = Counter()
    latencies = []
    errors = []
    retry_cases = []
    cap_cases = []
    for case in cases:
        grade = case["_grade"]
        category = case["category"]
        categories.setdefault(category, []).append(case)
        for reason, count in grade.done_reason_counts.items():
            done_reasons[reason] += count
        latencies.append(float(grade.grading_latency_ms))
        if grade.status == "error":
            errors.append(
                {"case_id": case["case_id"], "feedback": grade.feedback}
            )
        if grade.retries:
            retry_cases.append(
                {"case_id": case["case_id"], "retries": grade.retries}
            )
        if grade.leniency_cap_applied:
            cap_cases.append(case["case_id"])

    category_summary = {}
    for category, grouped in sorted(categories.items()):
        in_band = sum(
            _is_in_band(case)
            for case in grouped
        )
        scored_grades = [
            case["_grade"]
            for case in grouped
            if case["_grade"].status != "error"
            and case["_grade"].score is not None
        ]
        category_summary[category] = {
            "count": len(grouped),
            "graded_count": len(scored_grades),
            "error_count": sum(case["_grade"].status == "error" for case in grouped),
            "in_band": in_band,
            "mean_score": (
                round(
                    sum(grade.score for grade in scored_grades if grade.score is not None)
                    / len(scored_grades),
                    2,
                )
                if scored_grades
                else None
            ),
        }

    return {
        "case_count": len(cases),
        "in_band_by_category": category_summary,
        "errors": errors,
        "retry_count": sum(case["_grade"].retries for case in cases),
        "retry_cases": retry_cases,
        "leniency_caps_applied": len(cap_cases),
        "leniency_cap_cases": cap_cases,
        "done_reason_counts": dict(sorted(done_reasons.items())),
        "latency_ms": {
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="j9-real")
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.label):
        raise ValueError("--label may contain only letters, numbers, '.', '_' and '-'.")

    cases = _load_cases(args.cases)
    for case in cases:
        case["_grade"] = grade_answer(
            case["question"],
            case["student_answer"],
            course=case.get("course"),
            quiz_question_id=case["quiz_question_id"],
            db_path=settings.eval_database_path,
            source="eval",
        )
        grade = case["_grade"]
        print(
            f"{case['case_id']}: "
            f"{'ERROR (no grade)' if grade.status == 'error' or grade.score is None else f'{grade.score:g}/10'}"
        )
    summary = _summarize(cases)
    timestamp = _unique_timestamp(args.label)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"{timestamp}_{args.label}.json"
    manual_path = RESULTS_DIR / f"manual_check_{timestamp}.md"
    result_cases = [
        {
            key: value
            for key, value in case.items()
            if not key.startswith("_")
        }
        | {
            "score": case["_grade"].score,
            "max_score": case["_grade"].max_score,
            "status": case["_grade"].status,
            "correct_points": case["_grade"].correct_points,
            "missing_points": case["_grade"].missing_points,
            "contradicted_points": case["_grade"].contradicted_points,
            "point_assessments": [
                point.model_dump(mode="json")
                for point in case["_grade"].point_assessments
            ],
            "labels_downgraded": case["_grade"].labels_downgraded,
            "downgraded_labels": case["_grade"].downgraded_labels,
            "quote": case["_grade"].quote,
            "quote_verified": case["_grade"].quote_verified,
            "feedback": case["_grade"].feedback,
            "grading_latency_ms": case["_grade"].grading_latency_ms,
            "retries": case["_grade"].retries,
            "done_reason_counts": case["_grade"].done_reason_counts,
            "leniency_cap_applied": case["_grade"].leniency_cap_applied,
            "in_band": (
                _is_in_band(case)
            ),
        }
        for case in cases
    ]
    payload = {
        "run_config": {
            "label": args.label,
            "timestamp": timestamp,
            "provider": settings.llm_provider,
            "model": _model_name(),
            "collection": settings.collection_name,
            "grading_similarity_threshold": settings.grading_similarity_threshold,
            "database_path": str(settings.eval_database_path),
            "result_source": "eval",
            "cases_file": str(args.cases),
        },
        "summary": summary,
        "cases": result_cases,
    }
    with result_path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _manual_check(manual_path, cases)
    print(f"saved={result_path.relative_to(BACKEND_DIR)}")
    print(f"manual_check={manual_path.relative_to(BACKEND_DIR)}")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
