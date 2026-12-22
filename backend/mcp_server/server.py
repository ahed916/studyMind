"""MCP stdio server for the StudyMind course tools."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
from collections.abc import Callable
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, unquote

from mcp.server.fastmcp import Context, FastMCP


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

with redirect_stdout(sys.stderr):
    from app.config import settings
    from app.schemas import Grade, QuizQuestion
    from core import db, grading, mastery, quiz, rag, study_plan, vectorstore


server = FastMCP("StudyMind Course Tools")
_core_lock = threading.Lock()
_logger = logging.getLogger("studymind.mcp")
_logger.setLevel(logging.INFO)
_logger.propagate = False
if not _logger.handlers:
    _logger.addHandler(logging.StreamHandler(sys.stderr))


def _error(error_code: str, message: str) -> dict[str, str]:
    return {
        "status": "error",
        "error_code": error_code,
        "message": message,
    }


def _log_exception(operation: str) -> None:
    _logger.exception("MCP tool operation failed: %s", operation)


def _run_core(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with _core_lock, redirect_stdout(sys.stderr), db.user_scope(settings.mcp_user_id or None):
        return function(*args, **kwargs)


async def _call_core(
    function: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    return await asyncio.to_thread(_run_core, function, *args, **kwargs)


def _configured_user() -> str | None:
    user_id = settings.mcp_user_id
    return user_id.strip() if isinstance(user_id, str) and user_id.strip() else None


def _validate_course_resource_name(course: str) -> None:
    decoded = unquote(course)
    if (
        not decoded.strip()
        or decoded in {".", ".."}
        or "\x00" in decoded
        or "/" in decoded
        or "\\" in decoded
    ):
        raise ValueError("course must be a course name, not a filesystem path.")


@server.tool()
async def search_course(
    query: str,
    course: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Search indexed course material and return a cited answer.

    Args:
        query: A non-empty question of at most 1,000 characters.
        course: Optional course-name filter; omit it to search all courses.
        top_k: Number of retrieved passages, from 1 through 10.

    Returns the generated answer, whether course material was found, citations
    with document, page, and similarity score, and a status of ``answered`` or
    ``not_found``. The request is recorded in the real answer history.
    """
    if not query.strip() or len(query) > 1000:
        return _error("invalid_query", "query must contain 1 to 1,000 characters.")
    if not 1 <= top_k <= 10:
        return _error("invalid_top_k", "top_k must be between 1 and 10.")

    try:
        result = await _call_core(rag.answer, question=query, course=course, k=top_k)
        await _call_core(
            db.log_answer,
            question=query,
            answer=result.answer,
            found=result.found,
            citations=[
                citation.model_dump(mode="json")
                for citation in result.citations
            ],
            latency_ms=result.latency_ms,
        )
    except Exception:
        _log_exception("search_course")
        return _error("core_error", "Course search failed.")

    return {
        "answer": result.answer,
        "found": result.found,
        "citations": [
            {
                "doc": citation.doc,
                "page": citation.page,
                "score": citation.score,
            }
            for citation in result.citations
        ],
        "status": "answered" if result.found else "not_found",
    }


@server.tool()
async def get_weak_topics(
    course: str,
    limit: int = 10,
) -> dict[str, Any]:
    """Return real Leitner mastery data for the configured MCP user and course.

    Args:
        course: Exact name of an indexed course.
        limit: Maximum number of lowest-mastery notions to return, 1 through 100.

    Returns the course, ordered mastery records, and ``status=ok``. Configure
    ``MCP_USER_ID`` to an existing StudyMind account to access its mastery data.
    """
    if not course.strip():
        return _error("invalid_course", "course must not be empty.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        return _error("invalid_limit", "limit must be between 1 and 100.")
    user_id = _configured_user()
    if user_id is None:
        return _error(
            "user_not_configured",
            "Set MCP_USER_ID to an existing StudyMind user to read mastery data.",
        )
    try:
        topics = await _call_core(
            mastery.get_weak_topics,
            user_id,
            course,
            limit,
        )
    except Exception:
        _log_exception("get_weak_topics")
        return _error("core_error", "Could not load mastery data for this course.")
    return {"status": "ok", "course": course, "topics": topics}


@server.tool()
async def create_study_plan(
    course: str,
    exam_date: str,
    minutes_per_day: int = 30,
) -> dict[str, Any]:
    """Create a deterministic study plan through the exam date.

    Args:
        course: Exact course name to plan for.
        exam_date: Exam date in ISO format, ``YYYY-MM-DD``.
        minutes_per_day: Available revision time each day, from 1 to 1,440.

    Returns the ordered day-by-day plan using the configured user's due and
    weak notions. A past date, invalid date, or missing ``MCP_USER_ID`` is
    returned as a readable error.
    """
    if not course.strip():
        return _error("invalid_course", "course must not be empty.")
    if not 1 <= minutes_per_day <= 1440:
        return _error(
            "invalid_minutes_per_day",
            "minutes_per_day must be between 1 and 1,440.",
        )
    try:
        parsed_exam_date = date.fromisoformat(exam_date)
    except (TypeError, ValueError):
        return _error(
            "invalid_exam_date",
            "exam_date must be a valid ISO date in YYYY-MM-DD format.",
        )
    if parsed_exam_date.isoformat() != exam_date:
        return _error(
            "invalid_exam_date",
            "exam_date must be a valid ISO date in YYYY-MM-DD format.",
        )
    user_id = _configured_user()
    if user_id is None:
        return _error(
            "user_not_configured",
            "Set MCP_USER_ID to an existing StudyMind user to create a personal plan.",
        )
    try:
        plan = await _call_core(
            study_plan.create_study_plan,
            user_id,
            course,
            parsed_exam_date,
            minutes_per_day,
        )
    except ValueError as exc:
        return _error("invalid_study_plan", str(exc))
    except Exception:
        _log_exception("create_study_plan")
        return _error("core_error", "Could not create the study plan.")
    return {"status": "ok", "plan": plan.model_dump(mode="json")}


@server.tool()
async def generate_quiz(
    course: str,
    n: int = 5,
    doc: str | None = None,
    lang: str = "fr",
    types: Literal["mixed", "mcq", "short"] = "mixed",
    *,
    ctx: Context,
) -> dict[str, Any]:
    """Generate and save source-grounded quiz questions without revealing keys.

    Args:
        course: Course name to sample passages from.
        n: Requested number of questions, from 1 through 10.
        doc: Optional document-name filter within the course.
        lang: Language code for generated questions; defaults to French.
        types: Question format: mixed, multiple-choice (mcq), or short-answer.

    Returns saved question IDs, positions, types, wording, MCQ choices only,
    source document and page, counts produced/requested, and a compact
    generation-statistics summary. Correct answers and explanations are never
    returned. Fewer than the requested number may be produced; questions are
    not padded.
    """
    if not course.strip():
        return _error("invalid_course", "course must not be empty.")
    if not 1 <= n <= 10:
        return _error("invalid_n", "n must be between 1 and 10.")
    if not lang.strip():
        return _error("invalid_lang", "lang must not be empty.")

    try:
        loop = asyncio.get_running_loop()

        def report_progress(produced: int, requested: int, attempts: int) -> None:
            notification = ctx.report_progress(
                produced,
                requested,
                message=(
                    f"Accepted {produced} of {requested} questions "
                    f"after {attempts} attempts."
                ),
            )
            asyncio.run_coroutine_threadsafe(notification, loop).result()

        generated = await _call_core(
            quiz.generate_quiz,
            course=course,
            doc=doc,
            n=n,
            types=types,
            lang=lang,
            on_progress=report_progress,
        )
        quiz_id = await _call_core(db.save_quiz, generated)
        question_rows: list[dict[str, Any]] = []
        for position, question in enumerate(generated.questions, start=1):
            per_question = generated.stats.get("per_question_latency_ms", [])
            record = (
                per_question[position - 1]
                if position <= len(per_question)
                and isinstance(per_question[position - 1], dict)
                else {}
            )
            chunk_id = record.get("chunk_id")
            if not isinstance(chunk_id, str):
                raise ValueError(
                    f"Missing stored source chunk for question {position}."
                )
            stored = await _call_core(
                db.get_quiz_question_by_source,
                question.question,
                chunk_id,
            )
            if stored is None or stored["quiz_id"] != quiz_id:
                raise ValueError(
                    f"Could not retrieve saved ID for question {position}."
                )
            question_rows.append(
                {
                    "question_id": stored["id"],
                    "position": position,
                    "type": question.type,
                    "question": question.question,
                    **(
                        {"choices": question.choices}
                        if question.type == "mcq"
                        else {}
                    ),
                    "source": {
                        "doc": question.source.doc,
                        "page": question.source.page,
                    },
                }
            )
    except Exception:
        _log_exception("generate_quiz")
        return _error("core_error", "Quiz generation failed.")

    stats = generated.stats
    stats_summary = {
        "attempts": stats.get("attempts", 0),
        "retries": stats.get("retries", 0),
        "rejections": stats.get("rejections", {}),
        "total_latency_ms": stats.get("total_latency_ms", 0.0),
    }
    return {
        "quiz_id": quiz_id,
        "questions": question_rows,
        "produced": len(question_rows),
        "requested": n,
        "stats_summary": stats_summary,
    }


def _grade_question(row: dict[str, Any]) -> QuizQuestion:
    choices = (
        json.loads(row["choices_json"])
        if row["choices_json"] is not None
        else None
    )
    return QuizQuestion(
        type=row["type"],
        question=row["question"],
        choices=choices,
        correct_answer=row["correct_answer"],
        explanation=row["explanation"],
        source={"doc": row["source_doc"], "page": row["source_page"]},
    )


def _grade_result(
    grade: Grade,
    *,
    relevant_passage: str,
    source: dict[str, Any] | None,
) -> dict[str, Any]:
    verified_points = [
        {"point": assessment.point, "label": assessment.status}
        for assessment in grade.point_assessments
    ]
    if not verified_points:
        verified_points.extend(
            {"point": point, "label": "present"}
            for point in grade.correct_points
        )
        verified_points.extend(
            {"point": point, "label": "missing"}
            for point in grade.missing_points
        )

    result: dict[str, Any] = {
        "status": grade.status,
        "score": grade.score if grade.status == "graded" else None,
        "max_score": grade.max_score,
        "verified_points": verified_points,
        "feedback": grade.feedback,
        "relevant_passage": relevant_passage,
        "source": source,
        "latency_ms": grade.grading_latency_ms,
    }
    if grade.status == "graded":
        result["expected_answer"] = grade.expected_answer
    return result


@server.tool()
async def grade_answer(
    question_id: str | None,
    student_answer: str,
    user_choice: str | None = None,
    question: str | None = None,
    course: str | None = None,
) -> dict[str, Any]:
    """Grade a student response against its stored or retrieved course passage.

    Args:
        question_id: Optional string UUID of a saved quiz question. Stored
            multiple-choice questions use exact answer comparison.
        student_answer: Student response, limited to 2,000 characters.
        user_choice: Optional exact MCQ choice; when grading an MCQ this takes
            precedence over student_answer.
        question: Required question text when question_id is omitted.
        course: Optional course filter for retrieval-based grading.

    Returns grading status, score only for graded results, verified key points,
    feedback, supporting passage and source, expected answer only after grading,
    and grading latency. Empty and no-reference results have a null score.
    """
    if len(student_answer) > 2000:
        return _error(
            "answer_too_long",
            "student_answer must not exceed 2,000 characters.",
        )
    if user_choice is not None and len(user_choice) > 2000:
        return _error(
            "answer_too_long",
            "user_choice must not exceed 2,000 characters.",
        )
    if question_id is not None and not question_id.strip():
        return _error("invalid_question_id", "question_id must not be empty.")
    if question_id is None and (question is None or not question.strip()):
        return _error(
            "invalid_question",
            "question is required when question_id is omitted.",
        )
    if question is not None and len(question) > 1000:
        return _error("invalid_question", "question must not exceed 1,000 characters.")

    try:
        stored = (
            await _call_core(db.get_quiz_question, question_id)
            if question_id is not None
            else None
        )
        if question_id is not None and stored is None:
            return _error(
                "question_not_found",
                "The saved quiz question was not found.",
            )

        if stored is not None:
            answer_text = (
                user_choice
                if stored["type"] == "mcq" and user_choice is not None
                else student_answer
            )
            if stored["type"] == "mcq" and answer_text.strip():
                grade = await _call_core(
                    grading.grade_mcq,
                    _grade_question(stored),
                    answer_text,
                    quiz_question_id=question_id,
                    course=stored["course"],
                    source="real",
                )
            else:
                grade = await _call_core(
                    grading.grade_answer,
                    stored["question"],
                    answer_text,
                    course=stored["course"],
                    quiz_question_id=question_id,
                    source="real",
                )
            passage = stored["passage_text"]
            source = {"doc": stored["source_doc"], "page": stored["source_page"]}
        else:
            grade = await _call_core(
                grading.grade_answer,
                question,
                student_answer,
                course=course,
                source="real",
            )
            passage = grade.quote
            source = (
                {
                    "doc": grade.sources[0].doc,
                    "page": grade.sources[0].page,
                }
                if grade.sources
                else None
            )
    except Exception:
        _log_exception("grade_answer")
        return _error("core_error", "Answer grading failed.")

    return _grade_result(grade, relevant_passage=passage, source=source)


@server.resource(
    "studymind://courses",
    name="indexed_courses",
    description="List indexed course names and their passage-resource URIs.",
    mime_type="application/json",
)
async def indexed_courses() -> str:
    """List courses that have indexed course passages, excluding exam chunks."""
    try:
        chunks = await _call_core(vectorstore.list_course_chunks, None)
    except Exception:
        _log_exception("indexed_courses")
        raise RuntimeError("Could not list indexed courses.") from None
    courses = sorted(
        {
            chunk.course_name
            for chunk in chunks
            if chunk.document_type == "course"
        }
    )
    return json.dumps(
        [
            {
                "course": course,
                "uri": f"studymind://course/{quote(course, safe='')}/passages",
            }
            for course in courses
        ],
        ensure_ascii=False,
    )


@server.resource(
    "studymind://course/{course}/passages",
    name="course_passages",
    description="Read indexed passages for one course, including document and page.",
    mime_type="application/json",
)
async def course_passages(course: str) -> str:
    """Return passage text and source metadata for a course, never file paths."""
    _validate_course_resource_name(course)
    try:
        chunks = await _call_core(vectorstore.list_course_chunks, course)
    except Exception:
        _log_exception("course_passages")
        raise RuntimeError("Could not read indexed passages for this course.") from None
    passages = [
        {
            "chunk_id": chunk.id,
            "document": chunk.source,
            "page": chunk.page_number,
            "passage": chunk.content,
        }
        for chunk in chunks
        if chunk.document_type == "course"
    ]
    if not passages:
        raise ValueError(f"No indexed course passages found for course {course!r}.")
    return json.dumps(
        {"course": course, "count": len(passages), "passages": passages},
        ensure_ascii=False,
    )


@server.prompt(
    name="tutor_explain",
    description="Prepare a grounded explanation of a concept from a course.",
)
def tutor_explain(concept: str, course: str) -> str:
    """Build an explanation prompt.

    Args:
        concept: Course concept to explain.
        course: Exact indexed course to use as the source.
    """
    if not concept.strip() or not course.strip():
        raise ValueError("concept and course must not be empty.")
    return (
        f"Explain the concept {concept!r} using only indexed passages from "
        f"the course {course!r}. Give a clear step-by-step explanation and "
        "cite the source document and page for each key claim. If the course "
        "materials do not support the explanation, say so plainly."
    )


@server.prompt(
    name="quiz_me",
    description="Create an interactive quiz grounded in an indexed course.",
)
def quiz_me(course: str, n: int = 5) -> str:
    """Build an interactive quiz prompt.

    Args:
        course: Exact indexed course to use for questions.
        n: Number of questions to ask, from 1 through 10.
    """
    if not course.strip():
        raise ValueError("course must not be empty.")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10:
        raise ValueError("n must be between 1 and 10.")
    return (
        f"Quiz me on the indexed course {course!r} with {n} questions. Ask one "
        "question at a time, wait for my answer before continuing, and do not "
        "show the answer key in advance. Base every question and correction "
        "only on the course passages."
    )


@server.prompt(
    name="revision_plan",
    description="Create a revision plan up to an exam date using course mastery.",
)
def revision_plan(course: str, exam_date: str) -> str:
    """Build a revision-plan prompt.

    Args:
        course: Exact course to revise.
        exam_date: Exam date in ISO format, ``YYYY-MM-DD``.
    """
    if not course.strip():
        raise ValueError("course must not be empty.")
    try:
        parsed_date = date.fromisoformat(exam_date)
    except (TypeError, ValueError):
        raise ValueError("exam_date must use YYYY-MM-DD format.") from None
    if parsed_date.isoformat() != exam_date:
        raise ValueError("exam_date must use YYYY-MM-DD format.")
    return (
        f"Create a revision plan for the indexed course {course!r} up to "
        f"{exam_date}. Prioritize overdue and weak notions using the "
        "create_study_plan tool, balance the daily workload, and keep the "
        "final day to a light general review."
    )


def main() -> None:
    """Run the MCP server over stdio."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
