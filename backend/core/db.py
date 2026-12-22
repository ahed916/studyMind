"""SQLite persistence for quizzes, grading results, and answer history."""

from __future__ import annotations

import json
import sqlite3
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from app.config import settings
from app.schemas import Quiz
from core.vectorstore import list_course_chunks


SCHEMA_VERSION = 10
_ACTIVE_USER_ID: ContextVar[str | None] = ContextVar("studymind_active_user_id", default=None)


@contextmanager
def user_scope(user_id: str | None):
    token = _ACTIVE_USER_ID.set(user_id)
    try:
        yield
    finally:
        _ACTIVE_USER_ID.reset(token)


@contextmanager
def _connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    path = Path(db_path) if db_path is not None else settings.database_path
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        _initialize(connection)
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS quizzes (
            id TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            course TEXT,
            doc TEXT,
            lang TEXT NOT NULL,
            seed INTEGER,
            model TEXT NOT NULL,
            n_requested INTEGER NOT NULL,
            n_produced INTEGER NOT NULL,
            stats_json TEXT NOT NULL,
            user_id TEXT REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS quiz_questions (
            id TEXT PRIMARY KEY,
            quiz_id TEXT NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            type TEXT NOT NULL,
            question TEXT NOT NULL,
            choices_json TEXT,
            correct_answer TEXT NOT NULL,
            explanation TEXT NOT NULL,
            source_doc TEXT NOT NULL,
            source_page INTEGER NOT NULL,
            chunk_id TEXT NOT NULL,
            passage_text TEXT NOT NULL,
            notion TEXT,
            UNIQUE (quiz_id, position)
        );
        CREATE TABLE IF NOT EXISTS quiz_results (
            id TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            quiz_id TEXT REFERENCES quizzes(id) ON DELETE SET NULL,
            question_id TEXT REFERENCES quiz_questions(id) ON DELETE SET NULL,
            course TEXT,
            doc TEXT,
            question TEXT NOT NULL,
            user_answer TEXT NOT NULL,
            correct_answer TEXT NOT NULL,
            score REAL,
            max_score REAL NOT NULL,
            source_doc TEXT,
            source_page INTEGER,
            passage_text TEXT NOT NULL,
            grading_json TEXT NOT NULL,
            notion TEXT,
            source TEXT NOT NULL DEFAULT 'real'
                CHECK (source IN ('real', 'eval')),
                user_id TEXT REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS answer_history (
            id TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            found INTEGER NOT NULL,
            citations_json TEXT NOT NULL,
            latency_ms REAL NOT NULL,
            user_id TEXT REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            course TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS conversation_messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            sources_json TEXT NOT NULL,
            course TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            doc TEXT PRIMARY KEY,
            course TEXT NOT NULL,
            uploaded_at TEXT,
            size_bytes INTEGER CHECK (size_bytes IS NULL OR size_bytes >= 0),
            uploaded_by TEXT REFERENCES users(id),
            document_type TEXT NOT NULL DEFAULT 'course'
                CHECK (document_type IN ('course', 'exam'))
        );
        """
    )
    versions = connection.execute(
        "SELECT version FROM schema_version ORDER BY version"
    ).fetchall()
    if versions and max(row["version"] for row in versions) > SCHEMA_VERSION:
        raise RuntimeError("The database schema is newer than this application.")
    result_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(quiz_results)").fetchall()
    }
    if "source" not in result_columns:
        connection.execute(
            """
            ALTER TABLE quiz_results
            ADD COLUMN source TEXT NOT NULL DEFAULT 'real'
                CHECK (source IN ('real', 'eval'))
            """
        )
    if "notion" not in result_columns:
        connection.execute("ALTER TABLE quiz_results ADD COLUMN notion TEXT")
    question_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(quiz_questions)").fetchall()
    }
    if "notion" not in question_columns:
        connection.execute("ALTER TABLE quiz_questions ADD COLUMN notion TEXT")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            display_name TEXT,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            last_login_at TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,
            failed_logins INTEGER NOT NULL DEFAULT 0,
            locked_until TEXT,
            role TEXT NOT NULL DEFAULT 'user'
        );
        CREATE TABLE IF NOT EXISTS auth_login_padding (
            id INTEGER PRIMARY KEY CHECK(id = 1),
            touches INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            token_hash TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            revoked_at TEXT,
            replaced_by TEXT,
            family_id TEXT NOT NULL,
            secret_hash TEXT,
            user_agent TEXT,
            ip TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
        CREATE TABLE IF NOT EXISTS mastery (
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            course TEXT NOT NULL,
            notion TEXT NOT NULL,
            box INTEGER NOT NULL CHECK (box BETWEEN 1 AND 5),
            due_at TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
            correct INTEGER NOT NULL DEFAULT 0 CHECK (correct >= 0),
            last_score REAL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, course, notion)
        );
        CREATE INDEX IF NOT EXISTS idx_mastery_due
            ON mastery(user_id, course, due_at);
        """
    )
    for table, column, declaration in (
        ("quizzes", "user_id", "TEXT REFERENCES users(id)"),
        ("quiz_results", "user_id", "TEXT REFERENCES users(id)"),
        ("answer_history", "user_id", "TEXT REFERENCES users(id)"),
        ("documents", "uploaded_by", "TEXT REFERENCES users(id)"),
        ("sessions", "secret_hash", "TEXT"),
    ):
        columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
            connection.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_{column} ON {table}({column})")
    document_columns = {row["name"] for row in connection.execute("PRAGMA table_info(documents)")}
    if "pages" not in document_columns:
        connection.execute("ALTER TABLE documents ADD COLUMN pages INTEGER NOT NULL DEFAULT 0")
    if "chunks" not in document_columns:
        connection.execute("ALTER TABLE documents ADD COLUMN chunks INTEGER NOT NULL DEFAULT 0")
    if "document_type" not in document_columns:
        connection.execute(
            """
            ALTER TABLE documents
            ADD COLUMN document_type TEXT NOT NULL DEFAULT 'course'
                CHECK (document_type IN ('course', 'exam'))
            """
        )
    score_column = next(
        row
        for row in connection.execute("PRAGMA table_info(quiz_results)").fetchall()
        if row["name"] == "score"
    )
    if score_column["notnull"]:
        connection.execute("DROP INDEX IF EXISTS idx_quiz_results_user_id")
        connection.execute("ALTER TABLE quiz_results RENAME TO quiz_results_old")
        connection.execute(
            """
            CREATE TABLE quiz_results (
                id TEXT PRIMARY KEY,
                ts TEXT NOT NULL,
                quiz_id TEXT REFERENCES quizzes(id) ON DELETE SET NULL,
                question_id TEXT REFERENCES quiz_questions(id) ON DELETE SET NULL,
                course TEXT,
                doc TEXT,
                question TEXT NOT NULL,
                user_answer TEXT NOT NULL,
                correct_answer TEXT NOT NULL,
                score REAL,
                max_score REAL NOT NULL,
                source_doc TEXT,
                source_page INTEGER,
                passage_text TEXT NOT NULL,
                grading_json TEXT NOT NULL,
                notion TEXT,
                source TEXT NOT NULL DEFAULT 'real'
                    CHECK (source IN ('real', 'eval')),
                user_id TEXT REFERENCES users(id)
            )
            """
        )
        column_names = (
            "id",
            "ts",
            "quiz_id",
            "question_id",
            "course",
            "doc",
            "question",
            "user_answer",
            "correct_answer",
            "score",
            "max_score",
            "source_doc",
            "source_page",
            "passage_text",
            "grading_json",
            "notion",
            "source",
            "user_id",
        )
        columns = ", ".join(column_names)
        placeholders = ", ".join("?" for _ in column_names)
        old_rows = connection.execute(
            "SELECT " + columns + " FROM quiz_results_old"
        ).fetchall()
        for row in old_rows:
            values = [row[name] for name in column_names]
            if _grading_status(row["grading_json"]) == "error":
                values[column_names.index("score")] = None
            connection.execute(
                f"INSERT INTO quiz_results ({columns}) VALUES ({placeholders})",
                values,
            )
        connection.execute("DROP TABLE quiz_results_old")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_quiz_results_user_id ON quiz_results(user_id)")
    if not versions:
        connection.execute(
            "INSERT INTO schema_version (version) VALUES (?)",
            (SCHEMA_VERSION,),
        )
    elif max(row["version"] for row in versions) < SCHEMA_VERSION:
        connection.execute("DELETE FROM schema_version")
        connection.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))


def create_conversation(user_id: str, course: str | None = None, *, db_path: str | Path | None = None) -> dict[str, Any]:
    conversation_id = str(uuid4())
    timestamp = _timestamp()
    with _connection(db_path) as connection:
        connection.execute("INSERT INTO conversations (id,user_id,title,course,created_at,updated_at) VALUES (?,?,?,?,?,?)", (conversation_id, user_id, "Nouvelle conversation", course, timestamp, timestamp))
    return {"id": conversation_id, "title": "Nouvelle conversation", "course": course, "createdAt": timestamp, "updatedAt": timestamp, "messages": []}


def list_conversations(user_id: str, *, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    with _connection(db_path) as connection:
        rows = connection.execute("SELECT id,title,course,created_at,updated_at FROM conversations WHERE user_id=? ORDER BY updated_at DESC", (user_id,)).fetchall()
    return [{"id": row["id"], "title": row["title"], "course": row["course"], "createdAt": row["created_at"], "updatedAt": row["updated_at"]} for row in rows]


def get_conversation(conversation_id: str, user_id: str, *, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with _connection(db_path) as connection:
        row = connection.execute("SELECT id,title,course,created_at,updated_at FROM conversations WHERE id=? AND user_id=?", (conversation_id, user_id)).fetchone()
        if row is None: return None
        messages = connection.execute("SELECT id,question,answer,sources_json,course,created_at FROM conversation_messages WHERE conversation_id=? ORDER BY created_at,rowid", (conversation_id,)).fetchall()
    return {"id": row["id"], "title": row["title"], "course": row["course"], "createdAt": row["created_at"], "updatedAt": row["updated_at"], "messages": [{"id": m["id"], "question": m["question"], "answer": m["answer"], "sources": json.loads(m["sources_json"]), "course": m["course"], "createdAt": m["created_at"]} for m in messages]}


def add_conversation_message(conversation_id: str, user_id: str, question: str, answer: str, sources: Any, course: str | None, *, db_path: str | Path | None = None) -> None:
    timestamp = _timestamp()
    with _connection(db_path) as connection:
        row = connection.execute("SELECT title FROM conversations WHERE id=? AND user_id=?", (conversation_id, user_id)).fetchone()
        if row is None: raise ValueError("Conversation not found")
        title = question[:80].strip() or "Nouvelle conversation"
        if row["title"] == "Nouvelle conversation": connection.execute("UPDATE conversations SET title=?,course=?,updated_at=? WHERE id=?", (title, course, timestamp, conversation_id))
        else: connection.execute("UPDATE conversations SET updated_at=? WHERE id=?", (timestamp, conversation_id))
        connection.execute("INSERT INTO conversation_messages (id,conversation_id,question,answer,sources_json,course,created_at) VALUES (?,?,?,?,?,?,?)", (str(uuid4()), conversation_id, question, answer, _json(sources), course, timestamp))


def delete_conversation(conversation_id: str, user_id: str, *, db_path: str | Path | None = None) -> bool:
    with _connection(db_path) as connection:
        cursor = connection.execute("DELETE FROM conversations WHERE id=? AND user_id=?", (conversation_id, user_id))
    return cursor.rowcount > 0


def _grading_status(grading_json: str) -> str | None:
    try:
        grading = json.loads(grading_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(grading, dict):
        return None
    grade = grading.get("grade", grading)
    return grade.get("status") if isinstance(grade, dict) else None


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _model_name() -> str:
    provider = settings.llm_provider
    return getattr(settings, provider).model


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def save_quiz(
    quiz: Quiz,
    *,
    seed: int | None = None,
    model: str | None = None,
    user_id: str | None = None,
    db_path: str | Path | None = None,
) -> str:
    """Persist a generated quiz and each question's exact source passage."""
    if user_id is None:
        user_id = _ACTIVE_USER_ID.get()
    latency_records = quiz.stats.get("per_question_latency_ms", [])
    if not isinstance(latency_records, list):
        raise ValueError("Quiz stats per_question_latency_ms must be a list.")

    chunks = list_course_chunks(quiz.course) if quiz.questions else []
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    from core.mastery import normalize_notion

    questions: list[tuple[str, int, Any, str, str, str]] = []
    for position, question in enumerate(quiz.questions, start=1):
        record = (
            latency_records[position - 1]
            if position <= len(latency_records)
            and isinstance(latency_records[position - 1], dict)
            else {}
        )
        chunk_id = record.get("chunk_id")
        if not isinstance(chunk_id, str):
            matching = [
                chunk
                for chunk in chunks
                if chunk.source == question.source.doc
                and chunk.page_number == question.source.page
            ]
            if len(matching) != 1:
                raise ValueError(
                    "Cannot identify one exact source passage for quiz question "
                    f"{position}."
                )
            chunk = matching[0]
        else:
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                raise ValueError(
                    f"Source passage {chunk_id!r} for quiz question "
                    f"{position} was not found."
                )
        if (
            chunk.source != question.source.doc
            or chunk.page_number != question.source.page
        ):
            raise ValueError(
                f"Stored source metadata does not match quiz question {position}."
            )
        notion = normalize_notion(question.notion, quiz.course)
        questions.append(
            (str(uuid4()), position, question, chunk.id, chunk.content, notion)
        )

    quiz_id = str(uuid4())
    stats = dict(quiz.stats)
    n_requested = int(stats.get("requested", len(quiz.questions)))
    n_produced = int(stats.get("produced", len(quiz.questions)))
    with _connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO quizzes
                (id, ts, course, doc, lang, seed, model, n_requested,
                 n_produced, stats_json, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                quiz_id,
                _timestamp(),
                quiz.course,
                quiz.doc,
                quiz.lang,
                seed,
                model or _model_name(),
                n_requested,
                n_produced,
                _json(stats),
                user_id,
            ),
        )
        for question_id, position, question, chunk_id, passage_text, notion in questions:
            connection.execute(
                """
                INSERT INTO quiz_questions
                    (id, quiz_id, position, type, question, choices_json,
                     correct_answer, explanation, source_doc, source_page,
                     chunk_id, passage_text, notion)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question_id,
                    quiz_id,
                    position,
                    question.type,
                    question.question,
                    _json(question.choices) if question.choices is not None else None,
                    question.correct_answer,
                    question.explanation,
                    question.source.doc,
                    question.source.page,
                    chunk_id,
                    passage_text,
                    notion,
                ),
            )
    return quiz_id


def log_quiz_result(
    *,
    quiz_id: str | None,
    question_id: str | None,
    course: str | None,
    doc: str | None,
    question: str,
    user_answer: str,
    correct_answer: str,
    score: float | None,
    max_score: float,
    source_doc: str | None,
    source_page: int | None,
    passage_text: str,
    grading: Any,
    db_path: str | Path | None = None,
    source: str = "real",
    user_id: str | None = None,
    notion: str | None = None,
) -> str:
    """Persist one grading result with source provenance and the passage."""
    if source not in {"real", "eval"}:
        raise ValueError("source must be 'real' or 'eval'.")
    result_id = str(uuid4())
    if user_id is None:
        user_id = _ACTIVE_USER_ID.get()
    from core.mastery import normalize_notion

    with _connection(db_path) as connection:
        if notion is None and question_id is not None:
            question_row = connection.execute(
                "SELECT notion FROM quiz_questions WHERE id = ?",
                (question_id,),
            ).fetchone()
            notion = question_row["notion"] if question_row is not None else None
        if course is not None:
            notion = normalize_notion(notion, course)
        connection.execute(
            """
            INSERT INTO quiz_results
                (id, ts, quiz_id, question_id, course, doc, question,
                 user_answer, correct_answer, score, max_score, source_doc,
                 source_page, passage_text, grading_json, notion, source, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result_id,
                _timestamp(),
                quiz_id,
                question_id,
                course,
                doc,
                question,
                user_answer,
                correct_answer,
                score,
                max_score,
                source_doc,
                source_page,
                passage_text,
                _json(grading),
                notion,
                source,
                user_id,
            ),
        )
    return result_id


def log_answer(
    *,
    question: str,
    answer: str,
    found: bool,
    citations: Any,
    latency_ms: float,
    db_path: str | Path | None = None,
    user_id: str | None = None,
) -> str:
    """Record a RAG answer without changing the RAG answer function."""
    if user_id is None:
        user_id = _ACTIVE_USER_ID.get()
    answer_id = str(uuid4())
    with _connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO answer_history
                (id, ts, question, answer, found, citations_json, latency_ms, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                answer_id,
                _timestamp(),
                question,
                answer,
                int(found),
                _json(citations),
                latency_ms,
                user_id,
            ),
        )
    return answer_id


def log_rag_answer(
    question: str,
    result: Any,
    *,
    db_path: str | Path | None = None,
    user_id: str | None = None,
) -> str:
    """Persist a returned RAG answer at its call site without wrapping rag.answer."""
    return log_answer(
        question=question,
        answer=result.answer,
        found=result.found,
        citations=result.citations,
        latency_ms=result.latency_ms,
        db_path=db_path,
        user_id=user_id,
    )


def get_quiz_question(
    question_id: str,
    *,
    db_path: str | Path | None = None,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    """Load a persisted question together with its quiz and source passage."""
    if user_id is None:
        user_id = _ACTIVE_USER_ID.get()
    with _connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT qq.id, qq.quiz_id, qq.position, qq.type, qq.question,
                   qq.choices_json, qq.correct_answer, qq.explanation,
                   qq.source_doc, qq.source_page, qq.chunk_id, qq.passage_text,
                   qq.notion, q.course, q.doc
            FROM quiz_questions AS qq
            JOIN quizzes AS q ON q.id = qq.quiz_id
            WHERE qq.id = ? AND q.user_id IS ?
            """,
            (question_id, user_id),
        ).fetchone()
    return dict(row) if row is not None else None


def list_quiz_questions(
    quiz_id: str,
    *,
    db_path: str | Path | None = None,
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return only the public fields needed to display generated questions."""
    if user_id is None:
        user_id = _ACTIVE_USER_ID.get()
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT qq.id, qq.position, qq.type, qq.question, qq.choices_json,
                   qq.source_doc, qq.source_page
            FROM quiz_questions AS qq JOIN quizzes AS q ON q.id=qq.quiz_id
            WHERE qq.quiz_id = ? AND q.user_id IS ?
            ORDER BY qq.position
            """,
            (quiz_id, user_id),
        ).fetchall()
    return [dict(row) for row in rows]


def quiz_summary(
    quiz_id: str,
    *,
    db_path: str | Path | None = None,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    """Summarize only the latest graded real result for each quiz question."""
    if user_id is None:
        user_id = _ACTIVE_USER_ID.get()
    with _connection(db_path) as connection:
        quiz = connection.execute(
            "SELECT id FROM quizzes WHERE id = ? AND user_id IS ?",
            (quiz_id, user_id),
        ).fetchone()
        if quiz is None:
            return None
        rows = connection.execute(
            """
            SELECT qq.id AS question_id, qr.score, qr.grading_json
            FROM quiz_questions AS qq
            LEFT JOIN quiz_results AS qr
                ON qr.question_id = qq.id AND qr.source = 'real' AND qr.user_id IS ?
            WHERE qq.quiz_id = ?
            ORDER BY qr.rowid DESC
            """,
            (user_id, quiz_id),
        ).fetchall()

    latest: dict[str, tuple[str | None, Any]] = {}
    for row in rows:
        latest.setdefault(
            str(row["question_id"]),
            (
                _grading_status(row["grading_json"])
                if row["grading_json"] is not None
                else None,
                row["score"],
            ),
        )
    graded_scores = [
        float(score)
        for status, score in latest.values()
        if status == "graded" and score is not None
    ]
    graded_count = len(graded_scores)
    total = len(latest)
    return {
        "total": total,
        "graded": graded_count,
        "not_graded": total - graded_count,
        "mean_score": (
            round(sum(graded_scores) / graded_count, 2)
            if graded_scores
            else None
        ),
    }


def get_quiz_question_by_source(
    question: str,
    chunk_id: str,
    *,
    db_path: str | Path | None = None,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    """Find a stored question by its stable source chunk and exact wording."""
    if user_id is None:
        user_id = _ACTIVE_USER_ID.get()
    with _connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT qq.id, qq.quiz_id, qq.position, qq.type, qq.question,
                   qq.choices_json, qq.correct_answer, qq.explanation,
                   qq.source_doc, qq.source_page, qq.chunk_id, qq.passage_text,
                   q.course, q.doc
            FROM quiz_questions AS qq
            JOIN quizzes AS q ON q.id = qq.quiz_id
            WHERE qq.question = ? AND qq.chunk_id = ? AND q.user_id IS ?
            ORDER BY q.ts DESC, qq.position DESC
            LIMIT ?
            """,
            (question, chunk_id, user_id, 1),
        ).fetchone()
    return dict(row) if row is not None else None


def recent_history(
    limit: int = 20,
    *,
    db_path: str | Path | None = None,
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return the newest RAG answers first."""
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, ts, question, answer, found, citations_json, latency_ms
            FROM answer_history
            WHERE user_id IS ?
            ORDER BY ts DESC, rowid DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def stats(
    course: str | None = None,
    *,
    db_path: str | Path | None = None,
    include_eval: bool = False,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Summarize grading attempts, per-document scores, and weakest pages."""
    clauses = ["user_id IS ?"]
    parameters: tuple[Any, ...] = (user_id,)
    if not include_eval:
        clauses.append("source != 'eval'")
    if course is not None:
        clauses.append("course = ?")
        parameters += (course,)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT doc, source_doc, source_page, score, max_score "
            "FROM quiz_results" + where,
            parameters,
        ).fetchall()

    if not rows:
        return {
            "attempts": 0,
            "mean_score": None,
            "per_doc": [],
            "weakest_pages": [],
        }

    scores = [float(row["score"]) for row in rows if row["score"] is not None]
    documents: dict[str, list[float | None]] = {}
    pages: dict[tuple[str, int], list[float | None]] = {}
    for row in rows:
        doc_name = row["source_doc"]
        score = float(row["score"]) if row["score"] is not None else None
        if doc_name is not None:
            documents.setdefault(doc_name, []).append(score)
        if doc_name is not None and row["source_page"] is not None:
            pages.setdefault((doc_name, int(row["source_page"])), []).append(score)

    per_doc = [
        {
            "doc": doc_name,
            "attempts": len(doc_scores),
            "mean_score": (
                round(
                    sum(score for score in doc_scores if score is not None)
                    / sum(score is not None for score in doc_scores),
                    2,
                )
                if any(score is not None for score in doc_scores)
                else None
            ),
        }
        for doc_name, doc_scores in sorted(documents.items())
    ]
    weakest_pages = [
        {
            "doc": doc_name,
            "page": page,
            "attempts": len(page_scores),
            "mean_score": round(
                sum(score for score in page_scores if score is not None)
                / sum(score is not None for score in page_scores),
                2,
            ),
        }
        for (doc_name, page), page_scores in pages.items()
        if any(score is not None for score in page_scores)
    ]
    weakest_pages.sort(key=lambda item: (item["mean_score"], item["doc"], item["page"]))
    return {
        "attempts": len(rows),
        "mean_score": round(sum(scores) / len(scores), 2) if scores else None,
        "per_doc": per_doc,
        "weakest_pages": weakest_pages,
    }


def register_document(
    doc: str,
    course: str,
    uploaded_at: str,
    size_bytes: int,
    *,
    db_path: str | Path | None = None,
    uploaded_by: str | None = None,
    pages: int = 0,
    chunks: int = 0,
    document_type: str = "course",
) -> None:
    if document_type not in {"course", "exam"}:
        raise ValueError("document_type must be 'course' or 'exam'.")
    with _connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO documents
                (doc, course, uploaded_at, size_bytes, uploaded_by, pages, chunks, document_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc) DO UPDATE SET
                course = excluded.course,
                uploaded_at = excluded.uploaded_at,
                size_bytes = excluded.size_bytes
                , uploaded_by = excluded.uploaded_by
                , pages = excluded.pages
                , chunks = excluded.chunks
                , document_type = excluded.document_type
            """,
            (
                doc,
                course,
                uploaded_at,
                size_bytes,
                uploaded_by,
                pages,
                chunks,
                document_type,
            ),
        )


def document_registry(
    *,
    db_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT doc, course, uploaded_at, size_bytes, uploaded_by, pages, chunks,
                   document_type
            FROM documents
            """
        ).fetchall()
    return {str(row["doc"]): dict(row) for row in rows}


def remove_document_registry(
    doc: str,
    *,
    db_path: str | Path | None = None,
) -> None:
    with _connection(db_path) as connection:
        connection.execute("DELETE FROM documents WHERE doc = ?", (doc,))

def update_document_course(doc: str, course: str, *, db_path: str | Path | None = None) -> None:
    with _connection(db_path) as connection:
        connection.execute("UPDATE documents SET course = ? WHERE doc = ?", (course, doc))
