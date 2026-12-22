import json
import sqlite3

import pytest

from app.config import Settings
from app.schemas import Quiz, QuizQuestion, RagAnswer, RagCitation
from core import db
from app.schemas import DocumentChunk


def _chunk():
    return DocumentChunk(
        id="chunk-1",
        document_id="doc-1",
        content="Les dictionnaires associent des clés à des valeurs.",
        page_number=3,
        course_name="Python",
        document_type="course",
        source="cours_python.pdf",
    )


def _quiz():
    return Quiz(
        course="Python",
        doc="cours_python.pdf",
        lang="fr",
        questions=[
            QuizQuestion(
                type="short",
                question="Que relie un dictionnaire ?",
                correct_answer="Des clés et des valeurs.",
                explanation="Le passage le précise.",
                source={"doc": "cours_python.pdf", "page": 3},
            )
        ],
        stats={
            "requested": 1,
            "produced": 1,
            "per_question_latency_ms": [{"chunk_id": "chunk-1"}],
        },
    )


def test_save_quiz_and_log_result_preserve_source_and_passage(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "list_course_chunks", lambda _course: [_chunk()])
    db_path = tmp_path / "study.db"
    quiz_id = db.save_quiz(_quiz(), seed=42, model="test-model", db_path=db_path)

    with db._connection(db_path) as connection:
        quiz_row = connection.execute(
            "SELECT course, seed, model, n_requested, n_produced FROM quizzes "
            "WHERE id = ?",
            (quiz_id,),
        ).fetchone()
        question_row = connection.execute(
            "SELECT source_doc, source_page, chunk_id, passage_text "
            "FROM quiz_questions WHERE quiz_id = ?",
            (quiz_id,),
        ).fetchone()
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]

    assert tuple(quiz_row) == ("Python", 42, "test-model", 1, 1)
    assert tuple(question_row) == (
        "cours_python.pdf",
        3,
        "chunk-1",
        _chunk().content,
    )
    assert journal_mode.lower() == "wal"

    result_id = db.log_quiz_result(
        quiz_id=quiz_id,
        question_id=None,
        course="Python",
        doc="cours_python.pdf",
        question="Que relie un dictionnaire ?",
        user_answer="Les clés aux valeurs",
        correct_answer="Des clés et des valeurs.",
        score=8,
        max_score=10,
        source_doc="cours_python.pdf",
        source_page=3,
        passage_text=_chunk().content,
        grading={"status": "graded"},
        db_path=db_path,
    )
    with db._connection(db_path) as connection:
        row = connection.execute(
            "SELECT id, passage_text, grading_json FROM quiz_results WHERE id = ?",
            (result_id,),
        ).fetchone()
    assert row["passage_text"] == _chunk().content
    assert json.loads(row["grading_json"]) == {"status": "graded"}


def test_answer_history_and_stats_round_trip(tmp_path):
    db_path = tmp_path / "study.db"
    db.log_answer(
        question="Question",
        answer="Réponse",
        found=True,
        citations=[{"doc": "cours_python.pdf", "page": 3}],
        latency_ms=12.5,
        db_path=db_path,
    )
    assert db.recent_history(1, db_path=db_path)[0]["answer"] == "Réponse"

    for score, source_page in [(8, 3), (2, 4)]:
        db.log_quiz_result(
            quiz_id=None,
            question_id=None,
            course="Python",
            doc="cours_python.pdf",
            question="Question",
            user_answer="Réponse",
            correct_answer="Attendu",
            score=score,
            max_score=10,
            source_doc="cours_python.pdf",
            source_page=source_page,
            passage_text="Passage source.",
            grading={},
            db_path=db_path,
        )
    db.log_quiz_result(
        quiz_id=None,
        question_id=None,
        course="Python",
        doc="cours_python.pdf",
        question="Évaluation",
        user_answer="Réponse",
        correct_answer="Attendu",
        score=0,
        max_score=10,
        source_doc="cours_python.pdf",
        source_page=5,
        passage_text="Passage source.",
        grading={},
        db_path=db_path,
        source="eval",
    )

    summary = db.stats(course="Python", db_path=db_path)
    assert summary == {
        "attempts": 2,
        "mean_score": 5.0,
        "per_doc": [
            {"doc": "cours_python.pdf", "attempts": 2, "mean_score": 5.0}
        ],
        "weakest_pages": [
            {
                "doc": "cours_python.pdf",
                "page": 4,
                "attempts": 1,
                "mean_score": 2.0,
            },
            {
                "doc": "cours_python.pdf",
                "page": 3,
                "attempts": 1,
                "mean_score": 8.0,
            },
        ],
    }
    assert db.stats(course="Python", db_path=db_path, include_eval=True)[
        "attempts"
    ] == 3


def test_log_rag_answer_serializes_pydantic_citations(tmp_path):
    result = RagAnswer(
        answer="Réponse",
        citations=[
            RagCitation(
                doc="cours_python.pdf",
                course="Python",
                page=3,
                chunk_id="chunk-1",
                score=0.9,
            )
        ],
        found=True,
        uncited=False,
        latency_ms=12.5,
    )
    db_path = tmp_path / "answer.db"

    db.log_rag_answer("Question", result, db_path=db_path)

    history = db.recent_history(db_path=db_path)
    assert json.loads(history[0]["citations_json"]) == [
        {
            "doc": "cours_python.pdf",
            "course": "Python",
            "page": 3,
            "chunk_id": "chunk-1",
            "score": 0.9,
        }
    ]


def test_v1_database_migrates_existing_results_to_real_source(tmp_path):
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
        connection.execute("INSERT INTO schema_version (version) VALUES (1)")
        connection.execute(
            """
            CREATE TABLE quiz_results (
                id TEXT PRIMARY KEY, ts TEXT NOT NULL, quiz_id TEXT,
                question_id TEXT, course TEXT, doc TEXT, question TEXT NOT NULL,
                user_answer TEXT NOT NULL, correct_answer TEXT NOT NULL,
                score REAL NOT NULL, max_score REAL NOT NULL, source_doc TEXT,
                source_page INTEGER, passage_text TEXT NOT NULL,
                grading_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO quiz_results (
                id, ts, question, user_answer, correct_answer, score,
                max_score, passage_text, grading_json
            ) VALUES ('legacy', '2025-01-01', 'Q', 'A', 'A', 10, 10, 'P', '{}')
            """
        )
        connection.execute(
            """
            INSERT INTO quiz_results (
                id, ts, question, user_answer, correct_answer, score,
                max_score, passage_text, grading_json
            ) VALUES (
                'legacy-error', '2025-01-02', 'Q', 'A', 'A', 0, 10, 'P',
                '{"status":"error"}'
            )
            """
        )

    with db._connection(db_path) as connection:
        result = connection.execute(
            "SELECT source FROM quiz_results WHERE id = 'legacy'"
        ).fetchone()
        error_result = connection.execute(
            "SELECT score FROM quiz_results WHERE id = 'legacy-error'"
        ).fetchone()
        score_column = next(
            row
            for row in connection.execute(
                "PRAGMA table_info(quiz_results)"
            ).fetchall()
            if row["name"] == "score"
        )
        version = connection.execute(
            "SELECT version FROM schema_version"
        ).fetchone()[0]

    assert result["source"] == "real"
    assert error_result["score"] is None
    assert score_column["notnull"] == 0
    assert version == db.SCHEMA_VERSION


def test_v3_database_migration_adds_document_registry_and_preserves_rows(tmp_path):
    db_path = tmp_path / "schema-v3.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
        connection.execute("INSERT INTO schema_version (version) VALUES (3)")
        connection.execute(
            """
            CREATE TABLE quiz_results (
                id TEXT PRIMARY KEY, ts TEXT NOT NULL, quiz_id TEXT,
                question_id TEXT, course TEXT, doc TEXT, question TEXT NOT NULL,
                user_answer TEXT NOT NULL, correct_answer TEXT NOT NULL,
                score REAL, max_score REAL NOT NULL, source_doc TEXT,
                source_page INTEGER, passage_text TEXT NOT NULL,
                grading_json TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'real'
            )
            """
        )
        connection.execute(
            """
            INSERT INTO quiz_results (
                id, ts, question, user_answer, correct_answer, score,
                max_score, passage_text, grading_json, source
            ) VALUES ('old-result', '2026-01-01', 'Q', 'A', 'A', 8, 10, 'P', '{}', 'real')
            """
        )
        connection.execute(
            """
            CREATE TABLE answer_history (
                id TEXT PRIMARY KEY, ts TEXT NOT NULL, question TEXT NOT NULL,
                answer TEXT NOT NULL, found INTEGER NOT NULL,
                citations_json TEXT NOT NULL, latency_ms REAL NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO answer_history
            VALUES ('old-answer', '2026-01-01', 'Q', 'A', 1, '[]', 12.5)
            """
        )

    with db._connection(db_path) as connection:
        version = connection.execute(
            "SELECT version FROM schema_version"
        ).fetchone()[0]
        result = connection.execute(
            "SELECT id, score FROM quiz_results"
        ).fetchall()
        answer = connection.execute(
            "SELECT id, answer, latency_ms FROM answer_history"
        ).fetchall()
        document_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(documents)").fetchall()
        }
        quiz_result_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(quiz_results)").fetchall()
        }
        quiz_question_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(quiz_questions)").fetchall()
        }
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        padding_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='auth_login_padding'"
        ).fetchone()

    assert version == db.SCHEMA_VERSION
    assert [tuple(row) for row in result] == [("old-result", 8.0)]
    assert [tuple(row) for row in answer] == [("old-answer", "A", 12.5)]
    assert document_columns == {
        "doc",
        "course",
        "uploaded_at",
        "size_bytes",
        "uploaded_by",
        "pages",
        "chunks",
        "document_type",
    }
    assert "notion" in quiz_result_columns
    assert "notion" in quiz_question_columns
    assert "mastery" in tables
    assert padding_table[0] == "auth_login_padding"


def test_error_scores_are_excluded_from_journal_means(tmp_path):
    db_path = tmp_path / "study.db"
    db.log_quiz_result(
        quiz_id=None,
        question_id=None,
        course="Python",
        doc="cours_python.pdf",
        question="Question",
        user_answer="Réponse",
        correct_answer="Attendu",
        score=None,
        max_score=10,
        source_doc="cours_python.pdf",
        source_page=3,
        passage_text="Passage source.",
        grading={"status": "error"},
        db_path=db_path,
    )

    summary = db.stats(db_path=db_path)

    assert summary == {
        "attempts": 1,
        "mean_score": None,
        "per_doc": [
            {"doc": "cours_python.pdf", "attempts": 1, "mean_score": None}
        ],
        "weakest_pages": [],
    }


def test_quiz_summary_counts_only_latest_graded_real_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "list_course_chunks", lambda _course: [_chunk()])
    quiz = _quiz()
    quiz.questions.append(
        quiz.questions[0].model_copy(update={"question": "Question supplémentaire ?"})
    )
    quiz.stats = {
        "requested": 2,
        "produced": 2,
        "per_question_latency_ms": [
            {"chunk_id": "chunk-1"},
            {"chunk_id": "chunk-1"},
        ],
    }
    db_path = tmp_path / "summary.db"
    quiz_id = db.save_quiz(quiz, db_path=db_path)
    questions = db.list_quiz_questions(quiz_id, db_path=db_path)

    db.log_quiz_result(
        quiz_id=quiz_id,
        question_id=questions[0]["id"],
        course="Python",
        doc="cours_python.pdf",
        question="Question",
        user_answer="Réponse",
        correct_answer="Attendu",
        score=8,
        max_score=10,
        source_doc="cours_python.pdf",
        source_page=3,
        passage_text="Passage source.",
        grading={"status": "graded"},
        db_path=db_path,
    )
    db.log_quiz_result(
        quiz_id=quiz_id,
        question_id=questions[1]["id"],
        course="Python",
        doc="cours_python.pdf",
        question="Question supplémentaire ?",
        user_answer="",
        correct_answer="Attendu",
        score=0,
        max_score=10,
        source_doc="cours_python.pdf",
        source_page=3,
        passage_text="Passage source.",
        grading={"status": "empty"},
        db_path=db_path,
    )
    db.log_quiz_result(
        quiz_id=quiz_id,
        question_id=questions[1]["id"],
        course="Python",
        doc="cours_python.pdf",
        question="Question supplémentaire ?",
        user_answer="Réponse eval",
        correct_answer="Attendu",
        score=10,
        max_score=10,
        source_doc="cours_python.pdf",
        source_page=3,
        passage_text="Passage source.",
        grading={"status": "graded"},
        db_path=db_path,
        source="eval",
    )

    assert db.quiz_summary(quiz_id, db_path=db_path) == {
        "total": 2,
        "graded": 1,
        "not_graded": 1,
        "mean_score": 8.0,
    }


def test_missing_source_passage_is_not_silently_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "list_course_chunks", lambda _course: [])

    with pytest.raises(ValueError, match="was not found"):
        db.save_quiz(_quiz(), db_path=tmp_path / "study.db")


def test_recent_history_rejects_nonpositive_limit(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        db.recent_history(0, db_path=tmp_path / "study.db")


def test_database_environment_overrides_include_legacy_name(tmp_path, monkeypatch):
    database_path = tmp_path / "journal.db"
    eval_path = tmp_path / "grading-eval.db"
    monkeypatch.setenv("DB_PATH", str(database_path))
    monkeypatch.setenv("EVAL_DB_PATH", str(eval_path))
    monkeypatch.delenv("DATABASE_PATH", raising=False)

    config = Settings(_env_file=None)

    assert config.database_path == database_path
    assert config.eval_database_path == eval_path

    monkeypatch.delenv("DB_PATH")
    monkeypatch.setenv("DATABASE_PATH", str(database_path))
    legacy_config = Settings(_env_file=None)
    assert legacy_config.database_path == database_path
