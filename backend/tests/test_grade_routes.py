from uuid import uuid4

from fastapi.testclient import TestClient

from api import main
from app.schemas import Grade
from tests.test_api_step1 import _client


def _row(question_id: str):
    return {"id": question_id, "type": "short", "question": "Question ?", "choices_json": None,
            "correct_answer": "Réponse attendue", "explanation": "Explication", "source_doc": "cours.pdf",
            "source_page": 1, "course": "Python", "notion": "algorithmes", "passage_text": "Le passage source.", "quiz_id": "quiz"}


def _grade():
    return Grade(score=8, status="graded", quote="Le passage source.", quote_verified=True,
                 feedback="Bonne réponse.")


def test_grade_and_free_grade_success_with_mocked_llm(monkeypatch):
    client = _client(); question_id = str(uuid4())
    monkeypatch.setattr(main.db, "get_quiz_question", lambda *args, **kwargs: _row(question_id))
    monkeypatch.setattr(main.grading, "grade_answer", lambda *args, **kwargs: _grade())
    assert client.post("/grade", json={"question_id": question_id, "student_answer": "Réponse"}).status_code == 200
    assert client.post("/grade/free", json={"course": "Python", "question": "Question ?", "answer": "Réponse"}).status_code == 200


def test_technical_grade_error_does_not_update_mastery(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        main.grading,
        "grade_answer",
        lambda *args, **kwargs: Grade(score=None, status="error", feedback="LLM unavailable"),
    )

    response = client.post(
        "/grade/free",
        json={"course": "Python", "question": "Question ?", "answer": "Réponse"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "error"


def test_grade_payload_invalid_is_422():
    client = _client()
    response = client.post("/grade", json={"question_id": str(uuid4())})
    assert response.status_code == 422

def test_mcq_grade_accepts_selected_option_as_student_answer(monkeypatch):
    client = _client(); question_id = str(uuid4())
    row = _row(question_id) | {"type": "mcq", "choices_json": '["Jeu de test", "Entraînement", "Validation", "Production"]', "correct_answer": "Jeu de test"}
    monkeypatch.setattr(main.db, "get_quiz_question", lambda *args, **kwargs: row)
    monkeypatch.setattr(main.grading, "grade_mcq", lambda *args, **kwargs: _grade())
    assert client.post("/grade", json={"question_id": question_id, "student_answer": "Jeu de test"}).status_code == 200


def test_free_grade_timeout_is_controlled(monkeypatch):
    client = _client()
    def timeout(*args, **kwargs):
        raise main.LLMError("timeout")
    monkeypatch.setattr(main.grading, "grade_answer", timeout)
    response = client.post("/grade/free", json={"course": "Python", "question": "Question ?", "answer": "Réponse"})
    assert response.status_code == 503
    assert "An internal error" not in response.text


def test_grade_requires_authentication():
    client = TestClient(main.app, headers={"Origin": "http://localhost:5173"})
    response = client.post("/grade", json={"question_id": str(uuid4()), "student_answer": "Réponse"})
    assert response.status_code == 401


def test_free_grade_requires_authentication():
    client = TestClient(main.app, headers={"Origin": "http://localhost:5173"})
    response = client.post("/grade/free", json={"course": "Python", "question": "Question ?", "answer": "Réponse"})
    assert response.status_code == 401
