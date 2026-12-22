"""Generate timestamped J8 quiz samples from the controlled course collection."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from core.quiz import generate_quiz
from core.vectorstore import list_course_chunks


RESULTS_DIR = BACKEND_DIR / "eval" / "results" / "J8"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _unique_timestamp() -> str:
    timestamp = _timestamp()
    suffix = 1
    while (
        any(RESULTS_DIR.glob(f"{timestamp}_*.json"))
        or (RESULTS_DIR / f"manual_check_{timestamp}.md").exists()
    ):
        timestamp = f"{_timestamp()}_{suffix:02d}"
        suffix += 1
    return timestamp


def _table_cell(value: str) -> str:
    return value.replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def _model_name() -> str:
    if settings.llm_provider == "ollama":
        return settings.ollama.model
    if settings.llm_provider == "groq":
        return settings.groq.model
    if settings.llm_provider == "gemini":
        return settings.gemini.model
    return settings.cerebras.model


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return ordered[index]


def _run_config(
    course: str | None,
    doc: str | None,
    seed: int,
    run_label: str,
) -> dict[str, Any]:
    return {
        "run_label": run_label,
        "collection": settings.collection_name,
        "provider": settings.llm_provider,
        "model": _model_name(),
        "num_predict": settings.quiz_num_predict,
        "repair_num_predict": settings.quiz_repair_num_predict,
        "temperature": settings.quiz_temperature,
        "seed": seed,
        "dataset": None,
        "course": course,
        "doc": doc,
        "quiz_llm_verification": settings.quiz_llm_verification,
    }


def _save_run(
    timestamp: str,
    label: str,
    quiz: Any,
    run_config: dict[str, Any],
) -> Path:
    path = RESULTS_DIR / f"{timestamp}_{label}.json"
    payload = {
        "label": label,
        "quiz": quiz.model_dump(mode="json", exclude={"stats"}),
        "stats": quiz.stats,
        "rejected_candidates": quiz.stats.get("rejected_candidates", []),
        "run_config": run_config,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _latency_summary(quiz: Any) -> dict[str, float | int | None]:
    per_question = quiz.stats["per_question_latency_ms"]
    latencies = [float(entry["latency_ms"]) for entry in per_question]
    return {
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "total_latency_ms": float(quiz.stats["total_latency_ms"]),
    }


def _print_run_summary(label: str, quiz: Any) -> None:
    print(
        json.dumps(
            {
                "label": label,
                "requested": quiz.stats["requested"],
                "produced": quiz.stats["produced"],
                "rejections": quiz.stats["rejections"],
                "retries": quiz.stats["retries"],
                "done_reason_counts": quiz.stats["done_reason_counts"],
                **_latency_summary(quiz),
            },
            ensure_ascii=False,
        )
    )


def _manual_check(
    path: Path,
    run_label: str,
    quizzes: list[tuple[str, Any]],
    source_by_id: dict[str, str],
) -> None:
    entries: list[tuple[str, Any, dict[str, Any]]] = []
    for label, quiz in quizzes:
        latency_by_page = quiz.stats["per_question_latency_ms"]
        for question, latency in zip(quiz.questions, latency_by_page):
            entries.append((label, question, latency))

    lines = [
        f"# J8 quiz manual check — {run_label}",
        "",
        "Review each generated question against its exact indexed passage.",
        "",
        "| # | Run | Question | Choices | Correct answer | Explanation | Source | Verification verdict |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for index, (label, question, latency) in enumerate(entries[:10], start=1):
        source_text = source_by_id.get(latency["chunk_id"])
        if source_text is None:
            raise RuntimeError(
                f"Missing source passage for chunk {latency['chunk_id']!r}."
            )
        choices = "; ".join(question.choices or []) or "(short answer)"
        lines.append(
            f"| {index} | {_table_cell(label)} | "
            f"{_table_cell(question.question)} | {_table_cell(choices)} | "
            f"{_table_cell(question.correct_answer)} | "
            f"{_table_cell(question.explanation)} | "
            f"{question.source.doc}, p. {question.source.page} | "
            f"{latency.get('verification_verdict', 'not_run')} |"
        )
        lines.extend(
            [
                "",
                f"**Source passage (first 400 chars):** {source_text[:400]}",
                "",
                "**Manual review:** [ ] OK / [ ] not OK",
                "",
            ]
        )
    if len(entries) < 10:
        lines.extend(
            [
                f"Only {len(entries)} questions were produced across the runs; "
                "no questions were fabricated to fill the remaining slots.",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--label", default="j8-v2")
    args = parser.parse_args()
    if not args.label.strip():
        raise ValueError("--label cannot be empty.")

    if settings.collection_name == "courses":
        raise RuntimeError("Refusing to read from the courses backup collection.")
    if settings.collection_name != "courses_500_75":
        raise RuntimeError(
            "The J8 demo must run against courses_500_75; current collection is "
            f"{settings.collection_name!r}."
        )
    if settings.llm_provider != "ollama":
        raise RuntimeError("The J8 demo is configured for native Ollama.")
    if args.label == "j8-v2" and not settings.quiz_llm_verification:
        raise RuntimeError(
            "The j8-v2 demo requires QUIZ_LLM_VERIFICATION=true."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = _unique_timestamp()
    run_specs = [
        ("cours_python", "cours_python", "cours_python.pdf", 5),
        (
            "cours_machine_learning",
            "cours_machine_learning",
            "cours_machine_learning.pdf",
            5,
        ),
        ("all_courses", None, None, 10),
    ]
    quizzes = []
    for index, (label, course, doc, requested) in enumerate(run_specs):
        seed = args.seed + index
        quiz = generate_quiz(
            course,
            doc=doc,
            n=requested,
            types="mixed",
            lang="fr",
            seed=seed,
        )
        run_config = _run_config(course, doc, seed, args.label)
        output_path = _save_run(
            timestamp,
            f"{args.label}_{label}",
            quiz,
            run_config,
        )
        print(f"saved={output_path.relative_to(BACKEND_DIR)}")
        _print_run_summary(label, quiz)
        quizzes.append((label, quiz))

    source_by_id = {
        chunk.id: chunk.content
        for chunk in list_course_chunks(None)
    }
    manual_path = RESULTS_DIR / f"manual_check_{args.label}_{timestamp}.md"
    _manual_check(manual_path, args.label, quizzes, source_by_id)
    print(f"manual_check={manual_path.relative_to(BACKEND_DIR)}")


if __name__ == "__main__":
    main()
