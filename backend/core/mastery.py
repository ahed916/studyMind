"""Leitner spaced-repetition state for course notions."""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from core.db import _connection


_INTERVALS = (1, 2, 4, 8, 16)


def normalize_notion(notion: str | None, course: str | None = None) -> str:
    """Normalize a notion, using a course-wide key when no notion was found."""
    value = notion or ""
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = re.sub(r"\s+", " ", value).strip()
    if not value:
        course_key = unicodedata.normalize("NFKD", (course or "").casefold())
        course_key = "".join(
            char for char in course_key if not unicodedata.combining(char)
        )
        course_key = re.sub(r"\s+", " ", course_key).strip()
        value = f"general:{course_key or 'cours'}"
    return value[:60]


def _as_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _serialize(value: datetime) -> str:
    return value.isoformat(timespec="microseconds")


def _record(row: Any) -> dict[str, Any]:
    attempts = int(row["attempts"])
    correct = int(row["correct"])
    return {
        "user_id": row["user_id"],
        "course": row["course"],
        "notion": row["notion"],
        "box": int(row["box"]),
        "due_at": row["due_at"],
        "attempts": attempts,
        "correct": correct,
        "mastery": correct / attempts if attempts else 0.0,
        "last_score": row["last_score"],
        "updated_at": row["updated_at"],
    }


def update_mastery(
    user: str,
    course: str,
    notion: str | None,
    score: float,
    now: datetime | None = None,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Update Leitner state; score is a fraction from 0.0 to 1.0."""
    if not user.strip() or not course.strip():
        raise ValueError("user and course must not be empty.")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("score must be a number between 0 and 1.")
    score = float(score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("score must be a finite number between 0 and 1.")

    timestamp = _as_utc(now)
    key = normalize_notion(notion, course)
    with _connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT box, attempts, correct
            FROM mastery
            WHERE user_id = ? AND course = ? AND notion = ?
            """,
            (user, course, key),
        ).fetchone()
        if row is None:
            box, attempts, correct = 1, 0, 0
        else:
            box = int(row["box"])
            attempts = int(row["attempts"])
            correct = int(row["correct"])

        if score >= 0.8:
            box = min(box + 1, len(_INTERVALS))
            correct += 1
        elif score < 0.5:
            box = 1
        due_at = _serialize(timestamp + timedelta(days=_INTERVALS[box - 1]))
        updated_at = _serialize(timestamp)
        connection.execute(
            """
            INSERT INTO mastery
                (user_id, course, notion, box, due_at, attempts, correct,
                 last_score, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, course, notion) DO UPDATE SET
                box = excluded.box,
                due_at = excluded.due_at,
                attempts = excluded.attempts,
                correct = excluded.correct,
                last_score = excluded.last_score,
                updated_at = excluded.updated_at
            """,
            (
                user,
                course,
                key,
                box,
                due_at,
                attempts + 1,
                correct,
                score,
                updated_at,
            ),
        )
        updated = connection.execute(
            """
            SELECT user_id, course, notion, box, due_at, attempts, correct,
                   last_score, updated_at
            FROM mastery
            WHERE user_id = ? AND course = ? AND notion = ?
            """,
            (user, course, key),
        ).fetchone()
    return _record(updated)


def get_due_notions(
    user: str,
    course: str,
    now: datetime | None = None,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return due notions, including items whose due time equals ``now``."""
    if not user.strip() or not course.strip():
        raise ValueError("user and course must not be empty.")
    current_time = _serialize(_as_utc(now))
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT user_id, course, notion, box, due_at, attempts, correct,
                   last_score, updated_at
            FROM mastery
            WHERE user_id = ? AND course = ? AND due_at <= ?
            ORDER BY due_at, notion
            """,
            (user, course, current_time),
        ).fetchall()
    return [_record(row) for row in rows]


def get_weak_topics(
    user: str,
    course: str,
    limit: int | None = 10,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return the lowest mastery notions first, with due time as the tie-break."""
    if not user.strip() or not course.strip():
        raise ValueError("user and course must not be empty.")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError("limit must be a positive integer or None.")
    query = """
        SELECT user_id, course, notion, box, due_at, attempts, correct,
               last_score, updated_at
        FROM mastery
        WHERE user_id = ? AND course = ?
        ORDER BY
            CASE WHEN attempts = 0 THEN 0.0
                 ELSE CAST(correct AS REAL) / attempts END,
            due_at,
            notion
    """
    parameters: tuple[Any, ...] = (user, course)
    if limit is not None:
        query += " LIMIT ?"
        parameters += (limit,)
    with _connection(db_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [_record(row) for row in rows]
