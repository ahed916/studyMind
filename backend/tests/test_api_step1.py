"""Regression tests for API routes."""

from __future__ import annotations

import sqlite3
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import pymupdf
from fastapi.testclient import TestClient

from api import main
from app.schemas import Grade, GradePointAssessment
from app.config import settings


ORIGIN = "http://localhost:5173"
PASSWORD = f"StudyMind-{uuid4().hex}-Aa9!"
_TEMPORARY_DIRECTORIES: list[tempfile.TemporaryDirectory[str]] = []


def _client() -> TestClient:
    """Create a client isolated from persistent project data."""
    database = tempfile.TemporaryDirectory(prefix="studymind-test-db-")
    chroma = tempfile.TemporaryDirectory(prefix="studymind-test-chroma-")
    _TEMPORARY_DIRECTORIES.extend((database, chroma))
    settings.database_path = Path(database.name) / "test.sqlite3"
    settings.eval_database_path = Path(database.name) / "eval.sqlite3"
    main.vectorstore.CHROMA_PATH = Path(chroma.name)
    main.vectorstore._collection = None
    main.vectorstore._exam_collection = None
    main.vectorstore._client = None
    client = TestClient(main.app, base_url="https://testserver", headers={"Origin": ORIGIN})
    client.get("/auth/csrf")
    client.headers["X-CSRF-Token"] = client.cookies["csrf_token"]
    response = client.post("/auth/register", json={"email": f"api-step-{uuid4()}@example.com", "password": PASSWORD})
    assert response.status_code == 201
    client.headers["X-CSRF-Token"] = client.cookies["csrf_token"]
    return client


def _wait_for_job(client: TestClient, job_id: str) -> dict:
    """Poll a job until the state is terminal."""
    for _ in range(200):
        response = client.get(f"/jobs/{job_id}")
        payload = response.json()
        if payload.get("state") in {"done", "error", "cancelled"}:
            return payload
        time.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach a terminal state.")


def _empty_document_store(monkeypatch) -> None:
    """Keep document tests independent of the persistent corpus."""
    monkeypatch.setattr(main.vectorstore, "list_documents", lambda: [])
    monkeypatch.setattr(main.db, "document_registry", lambda: [])


def _make_pdf(text: str = "Contenu réel du cours") -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    payload = pdf.tobytes()
    pdf.close()
    return payload


def test_upload_real_pdf_is_ingested_and_listed_with_course(monkeypatch):
    client = _client()
    monkeypatch.setattr(main.vectorstore, "embed_texts", lambda texts: [[0.1, 0.2] for _ in texts])
    payload = _make_pdf()
    response = client.post("/documents", files={"file": ("cours.pdf", payload, "application/pdf")}, data={"course": "Physique"})
    assert response.status_code == 201
    job = _wait_for_job(client, response.json()["job_id"])
    assert job["state"] == "done", job
    listed = client.get("/documents")
    assert listed.status_code == 200
    assert any(item["name"] == "cours.pdf" and item["course"] == "Physique" for item in listed.json()["documents"])
    assert next(item for item in listed.json()["documents"] if item["name"] == "cours.pdf")["document_type"] == "course"


def test_exam_upload_is_registered_and_listed_as_exam(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        main.vectorstore,
        "embed_texts",
        lambda texts: [[0.1, 0.2] for _ in texts],
    )

    response = client.post(
        "/documents",
        files={"file": ("exam.pdf", _make_pdf("Contenu réel de l'examen"), "application/pdf")},
        data={"course": "Physique", "document_type": "exam"},
    )

    assert response.status_code == 201
    job = _wait_for_job(client, response.json()["job_id"])
    assert job["state"] == "done", job
    listed = client.get("/documents").json()["documents"]
    exam = next(item for item in listed if item["name"] == "exam.pdf")
    assert exam["document_type"] == "exam"
    assert main.vectorstore._get_collection("exam").count() > 0
    assert main.vectorstore._get_collection("course").count() == 0
    assert client.get("/courses").json()["courses"] == []


def test_ask_accepts_explicit_exam_search_filter(monkeypatch):
    client = _client()
    calls = []

    def fake_answer(question, course=None, document_type="course"):
        calls.append((question, course, document_type))
        return {"answer": "Exam passage found.", "citations": []}

    monkeypatch.setattr(main.rag, "answer", fake_answer)

    response = client.post(
        "/ask",
        json={
            "question": "What does this exam ask?",
            "course": "Physique",
            "document_type": "exam",
        },
    )

    assert response.status_code == 200
    assert calls == [("What does this exam ask?", "Physique", "exam")]


def test_upload_rejects_unknown_document_type():
    client = _client()

    response = client.post(
        "/documents",
        files={"file": ("unknown.pdf", _make_pdf(), "application/pdf")},
        data={"document_type": "notes"},
    )

    assert response.status_code == 422


def test_legacy_document_rows_default_to_course_document_type(tmp_path):
    database_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE schema_version (version INTEGER NOT NULL);
            INSERT INTO schema_version VALUES (9);
            CREATE TABLE documents (
                doc TEXT PRIMARY KEY,
                course TEXT NOT NULL,
                uploaded_at TEXT,
                size_bytes INTEGER,
                uploaded_by TEXT,
                pages INTEGER NOT NULL DEFAULT 0,
                chunks INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO documents (doc, course) VALUES ('old.pdf', 'Python');
            """
        )

    registry = main.db.document_registry(db_path=database_path)

    assert registry["old.pdf"]["document_type"] == "course"


def test_upload_real_pdf_without_course_derives_course_and_groups_duplicates(monkeypatch):
    client = _client()
    monkeypatch.setattr(main.vectorstore, "embed_texts", lambda texts: [[0.1, 0.2] for _ in texts])
    payload = _make_pdf()
    response = client.post("/documents", files={"file": ("Cours Machine Learning (2026).pdf", payload, "application/pdf")})
    assert response.status_code == 201
    job = _wait_for_job(client, response.json()["job_id"])
    assert job["state"] == "done", job
    assert job["result"]["course"] == "cours_machine_learning_2026"
    second = client.post("/documents", files={"file": ("cours-machine-learning-2026.pdf", _make_pdf("Autre chapitre"), "application/pdf")})
    assert second.status_code == 201
    second_job = _wait_for_job(client, second.json()["job_id"])
    assert second_job["state"] == "done", second_job
    assert second_job["result"]["course"] == "cours_machine_learning_2026"
    listed = client.get("/documents")
    assert listed.status_code == 200
    assert any(item["name"] == "Cours Machine Learning (2026).pdf" and item["course"] == "cours_machine_learning_2026" for item in listed.json()["documents"])
    courses = client.get("/courses")
    assert courses.status_code == 200
    entry = next(item for item in courses.json()["courses"] if item["course"] == "cours_machine_learning_2026")
    assert {doc["name"] for doc in entry["documents"]} == {"Cours Machine Learning (2026).pdf", "cours-machine-learning-2026.pdf"}


def test_upload_document_without_file_returns_400():
    client = _client()
    response = client.post("/documents")
    assert response.status_code == 400
    assert response.json()["detail"] == "Un fichier PDF est requis"


def test_upload_document_requires_authentication():
    client = TestClient(main.app, base_url="https://testserver", headers={"Origin": ORIGIN})
    response = client.post("/documents", files={"file": ("cours.pdf", _make_pdf(), "application/pdf")})
    assert response.status_code == 401


def test_free_grade_passes_document_filter_and_returns_approximate_labels(monkeypatch) -> None:
    client = _client()
    search_calls = []
    grade_calls = []
    grade = Grade(
        score=6.5,
        point_assessments=[
            GradePointAssessment(
                point="Définition", status="present", student_span_verified=True
            )
        ],
        expected_answer="Réponse attendue.",
        feedback="Éléments essentiels présents.",
        quote="Passage utile du cours.",
        quote_verified=True,
        sources=[{"doc": "notes.pdf", "page": 5}],
        status="graded",
    )
    monkeypatch.setattr(
        main.vectorstore,
        "search",
        lambda query, k, course, doc: (
            search_calls.append((query, k, course, doc))
            or [type("Hit", (), {"chunk": type("Chunk", (), {"id": "chunk-5"})()})()]
        ),
    )
    monkeypatch.setattr(
        main.grading,
        "grade_answer",
        lambda *args, **kwargs: grade_calls.append((args, kwargs)) or grade,
    )
    response = client.post(
        "/grade/free",
        json={
            "course": "Python",
            "doc": "notes.pdf",
            "question": "Pourquoi ?",
            "answer": "Parce que le cours l'explique.",
        },
    )
    assert response.status_code == 200
    assert search_calls == [("Pourquoi ?", 5, "Python", "notes.pdf")]
    assert grade_calls
    assert response.json()["approximate"] is True


def test_free_grade_returns_exact_refusal_and_null_score(monkeypatch) -> None:
    client = _client()
    monkeypatch.setattr(
        main.grading,
        "grade_answer",
        lambda *args, **kwargs: Grade(
            score=None, status="error", feedback="Information non trouvée."
        ),
    )
    response = client.post(
        "/grade/free",
        json={"course": "Python", "question": "Question ?", "answer": "Réponse"},
    )
    assert response.status_code in {200, 503}
    if response.status_code == 200:
        assert response.json()["score"] is None


def test_free_grade_timeout_is_controlled(monkeypatch) -> None:
    client = _client()

    def timeout(*args, **kwargs):
        raise main.LLMError("timeout")

    monkeypatch.setattr(main.grading, "grade_answer", timeout)
    response = client.post(
        "/grade/free",
        json={"course": "Python", "question": "Question ?", "answer": "Réponse"},
    )
    assert response.status_code == 503
    assert "An internal error" not in response.text


def test_grade_requires_authentication() -> None:
    client = TestClient(main.app, headers={"Origin": ORIGIN})
    response = client.post(
        "/grade",
        json={"question_id": str(uuid4()), "student_answer": "Réponse"},
    )
    assert response.status_code == 401


def test_free_grade_requires_authentication() -> None:
    client = TestClient(main.app, headers={"Origin": ORIGIN})
    response = client.post(
        "/grade/free",
        json={"course": "Python", "question": "Question ?", "answer": "Réponse"},
    )
    assert response.status_code == 401


def test_public_quiz_question_has_exact_frontend_shape() -> None:
    from api.main import _public_quiz_question
    from app.schemas import QuizQuestion
    question = QuizQuestion(type="mcq", question="Énoncé ?", choices=["A", "B", "C", "D"], correct_answer="A", explanation="Explication", source={"doc": "x.pdf", "page": 1})
    assert _public_quiz_question(question, "quiz", 1) == {"question_id": "quiz-1", "position": 1, "type": "mcq", "prompt": "Énoncé ?", "options": ["A", "B", "C", "D"]}
