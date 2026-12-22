"""Exercise the local HTTP API and save timing evidence for one real run."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from app.config import settings
from core import db


DEFAULT_QUESTIONS = [
    "Quelles sont les regles principales pour nommer une variable en Python ?",
    "How do you name a variable in Python?",
    "Quel est le prix actuel de l'immobilier a Lagos ?",
]


def _request(
    client: httpx.Client,
    method: str,
    path: str,
    calls: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    response = client.request(method, path, **kwargs)
    elapsed_ms = (time.perf_counter() - started) * 1000
    calls[f"{method} {path}"] = {
        "status_code": response.status_code,
        "client_latency_ms": round(elapsed_ms, 2),
    }
    if not response.is_success:
        raise RuntimeError(
            f"{method} {path} returned {response.status_code}: {response.text}"
        )
    return response.json()


def _poll_job(
    client: httpx.Client,
    job_id: str,
    calls: dict[str, Any],
    progress_events: list[dict[str, Any]],
    timeout_seconds: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    last_observation: tuple[Any, Any] | None = None
    while time.perf_counter() - started < timeout_seconds:
        job = _request(client, "GET", f"/jobs/{job_id}", calls)
        observation = (job["state"], job.get("progress"))
        if observation != last_observation:
            progress_events.append(
                {
                    "offset_ms": round((time.perf_counter() - started) * 1000, 2),
                    "state": job["state"],
                    "progress": job.get("progress"),
                }
            )
            last_observation = observation
        if job["state"] == "done":
            return job
        if job["state"] == "error":
            raise RuntimeError(f"Job {job_id} failed: {job.get('error')}")
        time.sleep(0.5)
    raise TimeoutError(f"Job {job_id} exceeded {timeout_seconds} seconds.")


def _quiz_attempts(quiz_id: str) -> list[dict[str, Any]]:
    with sqlite3.connect(settings.database_path) as connection:
        row = connection.execute(
            "SELECT stats_json FROM quizzes WHERE id = ?",
            (quiz_id,),
        ).fetchone()
    if row is None:
        raise RuntimeError("The saved quiz statistics were not found in the real database.")
    records = json.loads(row[0]).get("attempt_latencies_ms", [])
    return [
        {
            "attempt": index,
            "latency_ms": record.get("latency_ms"),
            "accepted": record.get("accepted"),
            "verification_latency_ms": record.get("verification_latency_ms"),
            "rejection_reason": record.get("rejection_reason"),
        }
        for index, record in enumerate(records, start=1)
    ]


def _grade_payload(question: dict[str, Any], answer: str | None) -> dict[str, Any]:
    if question["type"] == "mcq":
        if answer == "":
            return {"question_id": question["question_id"], "user_choice": ""}
        return {"question_id": question["question_id"], "user_choice": answer}
    return {"question_id": question["question_id"], "student_answer": answer or ""}


def _run_smoke(args: argparse.Namespace, result: dict[str, Any]) -> None:
    calls = result["calls"]
    uploaded_doc: str | None = None
    upload_job_id: str | None = None
    with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
        try:
            result["health"] = _request(client, "GET", "/health", calls)
            status = _request(client, "GET", "/status", calls)
            result["runtime"].update(status)
            if status["provider"] != "ollama" or not status["ollama_reachable"]:
                raise RuntimeError(
                    "The smoke run requires the configured Ollama provider to be reachable."
                )
            result["courses_before"] = _request(client, "GET", "/courses", calls)
            result["documents_before"] = _request(client, "GET", "/documents", calls)

            source_pdf = Path(args.pdf)
            if not source_pdf.is_file() or source_pdf.suffix.lower() != ".pdf":
                raise ValueError(f"Not a readable PDF file: {source_pdf}")
            doc_name = f"smoke-{uuid4().hex}.pdf"
            upload_response = _request(
                client,
                "POST",
                "/documents",
                calls,
                data={"course": args.course},
                files={
                    "file": (
                        doc_name,
                        source_pdf.read_bytes(),
                        "application/pdf",
                    )
                },
            )
            uploaded_doc = doc_name
            upload_job_id = upload_response["job_id"]
            document_job = _poll_job(
                client,
                upload_job_id,
                calls,
                result["document_progress_events"],
                args.document_timeout,
            )
            if document_job["state"] != "done":
                raise RuntimeError("PDF indexing did not finish.")
            result["document_upload"] = document_job["result"]
            result["documents_after_upload"] = _request(
                client,
                "GET",
                "/documents",
                calls,
            )
            result["courses_after_upload"] = _request(
                client,
                "GET",
                "/courses",
                calls,
            )

            assistant_timings = []
            for question in args.questions:
                started = time.perf_counter()
                answer = _request(
                    client,
                    "POST",
                    "/ask",
                    calls,
                    json={"question": question, "course": args.course, "top_k": 5},
                )
                assistant_timings.append(
                    {
                        "client_latency_ms": round(
                            (time.perf_counter() - started) * 1000,
                            2,
                        ),
                        "api_latency_ms": answer["latency_ms"],
                        "status": answer["status"],
                        "citation_count": len(answer["citations"]),
                    }
                )
            result["assistant_answers"] = assistant_timings

            quiz_start = time.perf_counter()
            quiz_response = _request(
                client,
                "POST",
                "/quizzes",
                calls,
                json={
                    "course": args.course,
                    "doc": doc_name,
                    "n": 5,
                    "types": "mixed",
                    "lang": "fr",
                },
            )
            quiz_job = _poll_job(
                client,
                quiz_response["job_id"],
                calls,
                result["quiz_progress_events"],
                args.quiz_timeout,
            )
            result["quiz_total_time_ms"] = round(
                (time.perf_counter() - quiz_start) * 1000,
                2,
            )
            quiz = quiz_job["result"]
            result["quiz"] = {
                "quiz_id": quiz["quiz_id"],
                "produced": quiz["produced"],
                "requested": quiz["requested"],
                "message": quiz.get("message"),
                "questions": [
                    {
                        "question_id": item["question_id"],
                        "type": item["type"],
                        "page": item["page"],
                    }
                    for item in quiz["questions"]
                ],
            }
            result["quiz_attempts"] = _quiz_attempts(quiz["quiz_id"])
            if len(quiz["questions"]) < 5:
                raise RuntimeError(
                    f"Only {len(quiz['questions'])} quiz question(s) were produced; "
                    "the three grading checks require five generated questions."
                )

            first = db.get_quiz_question(quiz["questions"][0]["question_id"])
            second = db.get_quiz_question(quiz["questions"][1]["question_id"])
            if first is None or second is None:
                raise RuntimeError("Saved quiz question details could not be loaded.")
            first_public = quiz["questions"][0]
            second_public = quiz["questions"][1]
            right_answer = first["correct_answer"]
            if second["type"] == "mcq":
                choices = json.loads(second["choices_json"])
                wrong_answer = next(
                    choice for choice in choices
                    if choice != second["correct_answer"]
                )
            else:
                wrong_answer = "Réponse volontairement incorrecte."
            grade_responses = [
                _request(
                    client,
                    "POST",
                    "/grade",
                    calls,
                    json=_grade_payload(first_public, right_answer),
                    timeout=args.quiz_timeout,
                ),
                _request(
                    client,
                    "POST",
                    "/grade",
                    calls,
                    json=_grade_payload(second_public, wrong_answer),
                    timeout=args.quiz_timeout,
                ),
                _request(
                    client,
                    "POST",
                    "/grade",
                    calls,
                    json=_grade_payload(first_public, ""),
                    timeout=args.quiz_timeout,
                ),
            ]
            result["grading_checks"] = [
                {
                    "status": grade["status"],
                    "score": grade["score"],
                    "max_score": grade["max_score"],
                }
                for grade in grade_responses
            ]
            result["quiz_summary"] = _request(
                client,
                "GET",
                f"/quizzes/{quiz['quiz_id']}/summary",
                calls,
            )

            result["free_grade"] = _request(
                client,
                "POST",
                "/grade/free",
                calls,
                json={
                    "course": args.course,
                    "doc": doc_name,
                    "question": args.questions[0],
                    "answer": "",
                },
            )
            result["history"] = _request(
                client,
                "GET",
                "/history?limit=10&offset=0",
                calls,
            )
            result["stats"] = _request(
                client,
                "GET",
                "/stats?limit=10&offset=0",
                calls,
            )
            delete_response = _request(
                client,
                "DELETE",
                f"/documents/{doc_name}",
                calls,
                json={"confirm": True},
            )
            result["document_delete"] = delete_response
            uploaded_doc = None
            upload_job_id = None
            result["outcome"] = "passed"
        finally:
            if uploaded_doc is not None and upload_job_id is not None:
                try:
                    deadline = time.monotonic() + max(args.document_timeout, 600)
                    job_response = client.get(f"/jobs/{upload_job_id}")
                    while (
                        job_response.is_success
                        and job_response.json()["state"] in {"queued", "running"}
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.5)
                        job_response = client.get(f"/jobs/{upload_job_id}")
                    if (
                        job_response.is_success
                        and job_response.json()["state"] == "done"
                    ):
                        cleanup = client.request(
                            "DELETE",
                            f"/documents/{uploaded_doc}",
                            json={"confirm": True},
                        )
                        result["cleanup_status_code"] = cleanup.status_code
                        if not cleanup.is_success:
                            result["cleanup_error"] = cleanup.text
                    else:
                        result["cleanup_error"] = (
                            "The upload job did not complete before cleanup timed out."
                        )
                except (httpx.HTTPError, ValueError) as exc:
                    result["cleanup_error"] = str(exc)


def _output_path(label: str) -> Path:
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_") or "smoke"
    directory = Path(__file__).resolve().parents[1] / "eval" / "results" / "J11"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    candidate = directory / f"{stamp}_{safe_label}.json"
    suffix = 1
    while candidate.exists():
        candidate = directory / f"{stamp}_{safe_label}_{suffix}.json"
        suffix += 1
    return candidate


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, help="Local PDF to upload for this run.")
    parser.add_argument("--course", required=True, help="Course name as stored in Chroma.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--label", default="api-smoke")
    parser.add_argument("--document-timeout", type=float, default=600)
    parser.add_argument("--quiz-timeout", type=float, default=600)
    parser.add_argument(
        "--questions",
        nargs=3,
        default=DEFAULT_QUESTIONS,
        metavar=("QUESTION_1", "QUESTION_2", "QUESTION_3"),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "database": str(settings.database_path),
        },
        "calls": {},
        "document_progress_events": [],
        "quiz_progress_events": [],
        "outcome": "failed",
    }
    error: str | None = None
    try:
        _run_smoke(args, result)
    except Exception as exc:
        error = str(exc)
        result["error"] = error
    result["completed_at"] = datetime.now(timezone.utc).isoformat()
    while True:
        output = _output_path(args.label)
        try:
            with output.open("x", encoding="utf-8") as file:
                result["result_file"] = str(output)
                json.dump(result, file, ensure_ascii=False, indent=2)
                file.write("\n")
            break
        except FileExistsError:
            continue
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if error is not None:
        print(f"Smoke run failed; evidence saved to {output}", file=sys.stderr)
        return 1
    print(f"Smoke run passed; evidence saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
