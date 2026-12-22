from datetime import date, datetime, timedelta, timezone

from fastapi.testclient import TestClient

from api import main
from app.config import settings
from core import db
from core.mastery import update_mastery
from tests.test_api_step1 import _client


def _register_course_document(course="Python"):
    db.register_document(
        f"{course.lower()}.pdf",
        course,
        datetime.now(timezone.utc).isoformat(),
        1024,
        pages=1,
        chunks=1,
    )


def test_weak_topics_route_returns_authenticated_user_topics():
    client = _client()
    user_id = client.get("/auth/me").json()["user"]["id"]
    update_mastery(
        user_id,
        "Python",
        "boucles",
        0.0,
        datetime.now(timezone.utc),
        db_path=settings.database_path,
    )

    response = client.get("/weak-topics", params={"course": "Python"})

    assert response.status_code == 200
    assert response.json()["course"] == "Python"
    assert response.json()["topics"][0]["notion"] == "boucles"


def test_weak_topics_route_can_return_all_topics_for_study_plan_panel():
    client = _client()
    user_id = client.get("/auth/me").json()["user"]["id"]
    now = datetime.now(timezone.utc)
    for index in range(11):
        update_mastery(
            user_id,
            "Python",
            f"notion {index}",
            0.0,
            now + timedelta(seconds=index),
            db_path=settings.database_path,
        )

    default_response = client.get("/weak-topics", params={"course": "Python"})
    all_response = client.get(
        "/weak-topics", params={"course": "Python", "include_all": "true"}
    )

    assert default_response.status_code == 200
    assert len(default_response.json()["topics"]) == 10
    assert all_response.status_code == 200
    assert len(all_response.json()["topics"]) == 11


def test_study_plan_route_returns_day_by_day_plan():
    client = _client()
    _register_course_document()
    user_id = client.get("/auth/me").json()["user"]["id"]
    update_mastery(
        user_id,
        "Python",
        "boucles",
        0.0,
        datetime.now(timezone.utc),
        db_path=settings.database_path,
    )
    exam_date = date.today() + timedelta(days=3)

    response = client.post(
        "/study-plan",
        json={
            "course": "Python",
            "exam_date": exam_date.isoformat(),
            "minutes_per_day": 30,
        },
    )

    assert response.status_code == 200
    plan = response.json()
    assert plan["course"] == "Python"
    assert len(plan["days"]) == 4
    assert [item["date"] for item in plan["days"]] == [
        (date.today() + timedelta(days=offset)).isoformat()
        for offset in range(4)
    ]
    assert plan["has_results"] is True
    assert "boucles" in plan["days"][0]["notions"]
    assert all(item["minutes"] == 30 for item in plan["days"])
    assert all(sum(activity["minutes"] for activity in item["activities"]) == 30 for item in plan["days"])


def test_study_plan_route_rejects_past_exam_date():
    client = _client()
    _register_course_document()

    response = client.post(
        "/study-plan",
        json={
            "course": "Python",
            "exam_date": (date.today() - timedelta(days=1)).isoformat(),
            "minutes_per_day": 30,
        },
    )

    assert response.status_code == 422
    assert "past" in response.json()["detail"]


def test_study_plan_route_rejects_course_without_registered_documents():
    client = _client()

    response = client.post(
        "/study-plan",
        json={
            "course": "Inconnu",
            "exam_date": (date.today() + timedelta(days=2)).isoformat(),
            "minutes_per_day": 30,
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "No documents are registered for this course."


def test_exam_today_route_returns_one_general_review_day_without_mastery():
    client = _client()
    _register_course_document()

    response = client.post(
        "/study-plan",
        json={
            "course": "Python",
            "exam_date": date.today().isoformat(),
            "minutes_per_day": 30,
        },
    )

    assert response.status_code == 200
    assert len(response.json()["days"]) == 1
    assert response.json()["days"][0]["focus"] == "general_review"
    assert response.json()["has_results"] is False


def test_weak_topics_route_requires_authentication():
    client = TestClient(main.app, headers={"Origin": "http://localhost:5173"})

    response = client.get("/weak-topics", params={"course": "Python"})

    assert response.status_code == 401


def test_study_plan_route_requires_authentication():
    client = TestClient(main.app, headers={"Origin": "http://localhost:5173"})

    response = client.post(
        "/study-plan",
        json={
            "course": "Python",
            "exam_date": (date.today() + timedelta(days=2)).isoformat(),
            "minutes_per_day": 30,
        },
    )

    assert response.status_code == 401
