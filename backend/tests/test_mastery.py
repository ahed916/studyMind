import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from app.schemas import DocumentChunk, Quiz, QuizQuestion
from core import db, grading
from core.mastery import get_due_notions, get_weak_topics, normalize_notion, update_mastery
from core.quiz import _validated_question


NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def _user(db_path, user_id="user-1"):
    with db._connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, f"{user_id}@example.test", "unused", NOW.isoformat()),
        )
    return user_id


def test_normalize_notion_removes_accents_and_reduces_whitespace():
    assert normalize_notion("  RÉseaux   de   neurones ") == "reseaux de neurones"


def test_normalize_notion_uses_general_course_fallback():
    assert normalize_notion(None, "  Économie   appliquée ") == "general:economie appliquee"


def test_normalize_notion_caps_length():
    assert len(normalize_notion("x" * 100)) == 60


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Une phrase d'introduction.\n2.3 Réseaux neuronaux", "2.3 reseaux neuronaux"),
        ("Un passage sans titre identifiable.", "general:python"),
    ],
)
def test_generated_question_uses_section_or_course_fallback(content, expected):
    chunk = DocumentChunk(
        id="chunk-1",
        document_id="doc-1",
        content=content,
        page_number=1,
        course_name="Python",
        document_type="course",
        source="cours.pdf",
    )
    question = _validated_question(
        {
            "type": "short",
            "question": "Que fait le concept ?",
            "correct_answer": "Une réponse.",
            "explanation": "Une explication.",
        },
        chunk,
    )
    assert question.notion == expected


def test_first_response_creates_box_one_and_one_day_due_date(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)

    row = update_mastery(user, "Python", "Boucles", 0.1, NOW, db_path=db_path)

    assert row["box"] == 1
    assert row["attempts"] == 1
    assert row["due_at"] == (NOW + timedelta(days=1)).isoformat(timespec="microseconds")


def test_update_mastery_uses_the_injected_clock(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    injected_now = NOW + timedelta(days=23, minutes=7)

    row = update_mastery(
        user, "Python", "Boucles", 0.0, injected_now, db_path=db_path
    )

    assert row["updated_at"] == injected_now.isoformat(timespec="microseconds")
    assert row["due_at"] == (
        injected_now + timedelta(days=1)
    ).isoformat(timespec="microseconds")


def test_good_response_moves_up_one_box(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)

    row = update_mastery(user, "Python", "Boucles", 1.0, NOW, db_path=db_path)

    assert row["box"] == 2
    assert row["due_at"] == (NOW + timedelta(days=2)).isoformat(timespec="microseconds")
    assert row["correct"] == 1


def test_bad_response_returns_to_box_one(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    update_mastery(user, "Python", "Boucles", 1.0, NOW, db_path=db_path)

    row = update_mastery(user, "Python", "Boucles", 0.49, NOW, db_path=db_path)

    assert row["box"] == 1
    assert row["attempts"] == 2
    assert row["correct"] == 1


def test_partial_response_keeps_box_unchanged(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    update_mastery(user, "Python", "Boucles", 1.0, NOW, db_path=db_path)

    row = update_mastery(user, "Python", "Boucles", 0.5, NOW, db_path=db_path)

    assert row["box"] == 2
    assert row["attempts"] == 2


def test_two_notions_keep_independent_leitner_state(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    update_mastery(user, "Python", "Boucles", 1.0, NOW, db_path=db_path)
    update_mastery(user, "Python", "Fonctions", 0.0, NOW, db_path=db_path)

    rows = {row["notion"]: row for row in get_weak_topics(user, "Python", db_path=db_path)}

    assert rows["boucles"]["box"] == 2
    assert rows["fonctions"]["box"] == 1
    assert rows["fonctions"]["mastery"] < rows["boucles"]["mastery"]


def test_due_notions_include_exact_due_time(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    updated = update_mastery(user, "Python", "Boucles", 0.0, NOW, db_path=db_path)
    due = datetime.fromisoformat(updated["due_at"])

    assert get_due_notions(user, "Python", due - timedelta(microseconds=1), db_path=db_path) == []
    assert get_due_notions(user, "Python", due, db_path=db_path)[0]["notion"] == "boucles"


def test_box_five_stays_capped_and_uses_sixteen_day_interval(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    for day in range(4):
        row = update_mastery(
            user,
            "Python",
            "Boucles",
            1.0,
            NOW + timedelta(days=day),
            db_path=db_path,
        )
    last = update_mastery(
        user, "Python", "Boucles", 1.0, NOW + timedelta(days=4), db_path=db_path
    )

    assert row["box"] == 5
    assert last["box"] == 5
    assert last["due_at"] == (
        NOW + timedelta(days=20)
    ).isoformat(timespec="microseconds")


def test_weak_topics_sort_by_mastery_then_due_date(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    update_mastery(user, "Python", "Connu", 1.0, NOW, db_path=db_path)
    update_mastery(user, "Python", "Faible", 0.0, NOW, db_path=db_path)
    update_mastery(user, "Python", "Partiel", 0.5, NOW, db_path=db_path)

    topics = get_weak_topics(user, "Python", db_path=db_path)

    assert [topic["notion"] for topic in topics] == ["faible", "partiel", "connu"]


def test_mastery_is_isolated_by_user_and_course(tmp_path):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)
    other_user = _user(db_path, "user-2")
    update_mastery(user, "Python", "Boucles", 0.0, NOW, db_path=db_path)

    assert get_weak_topics(other_user, "Python", db_path=db_path) == []
    assert get_weak_topics(user, "Maths", db_path=db_path) == []


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_invalid_scores_are_rejected(tmp_path, score):
    db_path = tmp_path / "mastery.db"
    user = _user(db_path)

    with pytest.raises(ValueError):
        update_mastery(user, "Python", "Boucles", score, NOW, db_path=db_path)


def test_old_question_and_result_rows_migrate_with_null_notion(tmp_path):
    db_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(db_path)
    connection.executescript(
        """
        CREATE TABLE schema_version (version INTEGER NOT NULL);
        INSERT INTO schema_version VALUES (8);
        CREATE TABLE quiz_questions (
            id TEXT PRIMARY KEY, quiz_id TEXT NOT NULL, position INTEGER NOT NULL,
            type TEXT NOT NULL, question TEXT NOT NULL, choices_json TEXT,
            correct_answer TEXT NOT NULL, explanation TEXT NOT NULL,
            source_doc TEXT NOT NULL, source_page INTEGER NOT NULL,
            chunk_id TEXT NOT NULL, passage_text TEXT NOT NULL
        );
        CREATE TABLE quiz_results (
            id TEXT PRIMARY KEY, ts TEXT NOT NULL, quiz_id TEXT,
            question_id TEXT, course TEXT, doc TEXT, question TEXT NOT NULL,
            user_answer TEXT NOT NULL, correct_answer TEXT NOT NULL, score REAL,
            max_score REAL NOT NULL, source_doc TEXT, source_page INTEGER,
            passage_text TEXT NOT NULL, grading_json TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'real', user_id TEXT
        );
        INSERT INTO quiz_questions VALUES
            ('old-question', 'old-quiz', 1, 'short', 'Q', NULL, 'A', 'E',
             'cours.pdf', 1, 'chunk', 'passage');
        INSERT INTO quiz_results VALUES
            ('old-result', '2026-01-01T00:00:00+00:00', NULL, 'old-question',
             'Python', 'cours.pdf', 'Q', 'A', 'A', 10, 10, 'cours.pdf', 1,
             'passage', '{"status":"graded"}', 'real', NULL);
        """
    )
    connection.commit()
    connection.close()

    with db._connection(db_path) as migrated:
        question = migrated.execute(
            "SELECT notion FROM quiz_questions WHERE id = 'old-question'"
        ).fetchone()
        result = migrated.execute(
            "SELECT notion FROM quiz_results WHERE id = 'old-result'"
        ).fetchone()
        version = migrated.execute("SELECT max(version) FROM schema_version").fetchone()[0]

    assert question["notion"] is None
    assert result["notion"] is None
    assert version == db.SCHEMA_VERSION


def test_technical_grading_error_does_not_update_mastery(tmp_path, monkeypatch):
    db_path = tmp_path / "grading-error.db"
    user = _user(db_path)
    reference = grading._Reference(
        course="Python",
        doc="cours.pdf",
        question_id=None,
        quiz_id=None,
        expected_answer="Réponse",
        source_doc="cours.pdf",
        source_page=1,
        chunk_id="chunk-1",
        passage_text="Le passage source.",
        notion="boucles",
    )
    monkeypatch.setattr(
        grading,
        "_retrieve_reference",
        lambda *_args, **_kwargs: reference,
    )

    class BrokenLLM:
        def generate_with_metadata(self, *_args, **_kwargs):
            raise grading.LLMError("temporary model failure")

    monkeypatch.setattr(grading, "LLMClient", BrokenLLM)
    result = grading.grade_answer(
        "Question ?",
        "Réponse",
        course="Python",
        user_id=user,
        db_path=db_path,
    )

    assert result.status == "error"
    assert get_weak_topics(user, "Python", db_path=db_path) == []


def test_saving_quiz_persists_normalized_question_notion(tmp_path, monkeypatch):
    db_path = tmp_path / "quiz.db"
    user = _user(db_path)
    chunk = DocumentChunk(
        id="chunk-1",
        document_id="doc-1",
        content="Les boucles permettent de répéter des instructions.",
        page_number=1,
        course_name="Python",
        document_type="course",
        source="cours.pdf",
    )
    monkeypatch.setattr(db, "list_course_chunks", lambda _course: [chunk])
    quiz_id = db.save_quiz(
        Quiz(
            course="Python",
            doc="cours.pdf",
            lang="fr",
            questions=[
                QuizQuestion(
                    type="short",
                    question="Que font les boucles ?",
                    correct_answer="Elles répètent des instructions.",
                    explanation="Explication.",
                    source={"doc": "cours.pdf", "page": 1},
                    notion="  RÉpétition   d'instructions ",
                )
            ],
            stats={"per_question_latency_ms": [{"chunk_id": chunk.id}]},
        ),
        user_id=user,
        db_path=db_path,
    )

    with db._connection(db_path) as connection:
        row = connection.execute(
            "SELECT id, notion FROM quiz_questions WHERE quiz_id = ?", (quiz_id,)
        ).fetchone()
    assert row["notion"] == "repetition d'instructions"

    db.log_quiz_result(
        quiz_id=quiz_id,
        question_id=row["id"],
        course="Python",
        doc="cours.pdf",
        question="Que font les boucles ?",
        user_answer="Elles répètent des instructions.",
        correct_answer="Elles répètent des instructions.",
        score=10,
        max_score=10,
        source_doc="cours.pdf",
        source_page=1,
        passage_text=chunk.content,
        grading={"status": "graded"},
        user_id=user,
        db_path=db_path,
    )
    with db._connection(db_path) as connection:
        result = connection.execute(
            "SELECT notion FROM quiz_results WHERE question_id = ?", (row["id"],)
        ).fetchone()
    assert result["notion"] == row["notion"]
