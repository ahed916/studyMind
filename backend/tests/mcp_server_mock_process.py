"""Launch the real MCP server with test-only core substitutions."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.llm import LLMError
from app.schemas import Quiz, QuizQuestion, RagAnswer, RagCitation
from core import db, grading, quiz, rag
from mcp_server.server import main


STATE_FILE = Path(os.environ["MCP_TEST_STATE_FILE"])
PROGRESS_ACK_FILE = Path(os.environ["MCP_TEST_PROGRESS_ACK_FILE"])
GENERATION_FINISHED_FILE = Path(os.environ["MCP_TEST_GENERATION_FINISHED_FILE"])
QUIZ_ID = "mock-quiz-id"
PASSAGE = "The stored passage supports this question. It is exact."


def _record(name: str) -> None:
    with STATE_FILE.open("a", encoding="utf-8") as state:
        state.write(name + "\n")


def _row(
    question_id: str,
    question_type: str,
    question: str,
    correct_answer: str,
) -> dict[str, object]:
    choices = (
        ["Alpha", "Beta", "Gamma", "Delta"]
        if question_type == "mcq"
        else None
    )
    return {
        "id": question_id,
        "quiz_id": QUIZ_ID,
        "position": 1,
        "type": question_type,
        "question": question,
        "choices_json": json.dumps(choices) if choices is not None else None,
        "correct_answer": correct_answer,
        "explanation": "Secret explanation.",
        "source_doc": "course.pdf",
        "source_page": 2,
        "chunk_id": "chunk-" + question_id,
        "passage_text": PASSAGE,
        "course": "Python",
        "doc": "course.pdf",
    }


ROWS = {
    "question-short": _row(
        "question-short", "short", "Explain the stored passage.", "A stored answer."
    ),
    "question-mcq": _row(
        "question-mcq", "mcq", "Choose the exact answer.", "Alpha"
    ),
    "question-empty": _row(
        "question-empty", "short", "Explain the stored passage.", "A stored answer."
    ),
}


def _search(question: str, course: str | None = None, k: int = 5):
    if question == "raise":
        raise RuntimeError("private core detail")
    return RagAnswer(
        answer="A cited answer.",
        found=True,
        citations=[
            RagCitation(
                doc="course.pdf",
                course="Python",
                page=2,
                chunk_id="search-chunk",
                score=0.91,
            )
        ],
        uncited=False,
        latency_ms=3.0,
    )


def _generate(
    course: str,
    doc: str | None = None,
    n: int = 5,
    types: str = "mixed",
    lang: str = "fr",
    on_progress: Callable[[int, int, int], None] | None = None,
) -> Quiz:
    questions = [
        QuizQuestion(
            type="short",
            question="Explain the stored passage.",
            correct_answer="A stored answer.",
            explanation="Secret explanation.",
            source={"doc": "course.pdf", "page": 2},
        ),
        QuizQuestion(
            type="mcq",
            question="Choose the exact answer.",
            choices=["Alpha", "Beta", "Gamma", "Delta"],
            correct_answer="Alpha",
            explanation="Secret explanation.",
            source={"doc": "course.pdf", "page": 2},
        ),
    ][:n]
    generated = Quiz(
        course=course,
        doc=doc,
        lang=lang,
        questions=questions,
        stats={
            "attempts": len(questions),
            "produced": len(questions),
            "requested": n,
            "retries": 0,
            "rejections": {},
            "total_latency_ms": 4.0,
            "per_question_latency_ms": [
                {"chunk_id": "chunk-question-short"},
                {"chunk_id": "chunk-question-mcq"},
            ][:n],
        },
    )
    if on_progress is not None:
        for produced in range(1, len(questions) + 1):
            on_progress(produced, n, produced)
            deadline = time.monotonic() + 5
            while True:
                try:
                    acknowledged = float(
                        PROGRESS_ACK_FILE.read_text(encoding="utf-8")
                    )
                except (FileNotFoundError, PermissionError, ValueError):
                    acknowledged = 0.0
                if acknowledged >= produced:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Client did not receive early progress.")
                time.sleep(0.01)
    GENERATION_FINISHED_FILE.write_text("finished", encoding="utf-8")
    return generated


def _get_question(question_id: str, db_path=None, user_id=None):
    del user_id
    return ROWS.get(question_id)


def _get_question_by_source(question: str, chunk_id: str, db_path=None, user_id=None):
    del user_id
    row = next(
        (
            candidate
            for candidate in ROWS.values()
            if candidate["question"] == question
            and candidate["chunk_id"] == chunk_id
        ),
        None,
    )
    return row


class _TrackingLLM:
    def __init__(self, *_args, **_kwargs) -> None:
        _record("llm_called")

    def generate_with_metadata(self, *_args, **_kwargs):
        raise LLMError("mocked grading provider failure")


with (
    patch.object(rag, "answer", _search),
    patch.object(db, "log_answer", lambda **_kwargs: "mock-answer"),
    patch.object(quiz, "generate_quiz", _generate),
    patch.object(db, "save_quiz", lambda *_args, **_kwargs: QUIZ_ID),
    patch.object(db, "get_quiz_question", _get_question),
    patch.object(db, "get_quiz_question_by_source", _get_question_by_source),
    patch.object(db, "log_quiz_result", lambda **_kwargs: "mock-result"),
    patch.object(grading, "search", lambda *_args, **_kwargs: []),
    patch.object(grading, "LLMClient", _TrackingLLM),
):
    main()
