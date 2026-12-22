from datetime import date, datetime, timedelta, timezone

import pytest

from core import db
from core.mastery import update_mastery
from core.study_plan import create_study_plan


TODAY = date(2026, 12, 20)
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def _user(db_path):
    with db._connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            ("planner-user", "planner@example.test", "unused", NOW.isoformat()),
        )
    return "planner-user"


def test_plan_has_one_date_per_day_inclusive_and_ordered(tmp_path):
    db_path = tmp_path / "planner.sqlite3"
    user = _user(db_path)

    plan = create_study_plan(
        user, "Python", date(2026, 12, 24), 30, TODAY, db_path=db_path
    )

    assert [item.date for item in plan.days] == [
        date(2026, 12, day) for day in range(20, 25)
    ]
    assert len(plan.days) == 5


def test_weak_notion_precedes_mastered_notion(tmp_path):
    db_path = tmp_path / "planner.sqlite3"
    user = _user(db_path)
    update_mastery(
        user,
        "Python",
        "notion faible",
        0.0,
        NOW - timedelta(days=3),
        db_path=db_path,
    )
    update_mastery(
        user,
        "Python",
        "notion maîtrisée",
        1.0,
        NOW - timedelta(days=1),
        db_path=db_path,
    )

    plan = create_study_plan(
        user, "Python", date(2026, 12, 24), 15, TODAY, db_path=db_path
    )

    assert plan.days[0].notions == ["notion faible"]
    assert plan.days[1].notions == ["notion maitrisee"]


def test_last_two_days_are_full_global_reviews(tmp_path):
    db_path = tmp_path / "planner.sqlite3"
    user = _user(db_path)

    plan = create_study_plan(
        user, "Python", date(2026, 12, 22), 30, TODAY, db_path=db_path
    )

    assert [item.focus for item in plan.days] == [
        "general_review", "general_review", "general_review"
    ]
    assert [item.minutes for item in plan.days] == [30, 30, 30]
    assert all(sum(activity.minutes for activity in item.activities) == 30 for item in plan.days)
    assert not plan.has_results


def test_exam_today_produces_one_general_review_item(tmp_path):
    db_path = tmp_path / "planner.sqlite3"
    user = _user(db_path)
    update_mastery(user, "Python", "boucles", 0.0, NOW, db_path=db_path)

    plan = create_study_plan(user, "Python", TODAY, 25, TODAY, db_path=db_path)

    assert len(plan.days) == 1
    assert plan.days[0].date == TODAY
    assert plan.days[0].focus == "general_review"
    assert plan.days[0].minutes == 25
    assert plan.days[0].notions == ["boucles"]
    assert plan.has_results
    assert sum(activity.minutes for activity in plan.days[0].activities) == 25


def test_due_topics_exceed_daily_budget_and_roll_forward_within_budget(tmp_path):
    db_path = tmp_path / "planner.sqlite3"
    user = _user(db_path)
    for index in range(7):
        update_mastery(
            user,
            "Python",
            f"notion {index}",
            0.0,
            NOW - timedelta(days=3) + timedelta(seconds=index),
            db_path=db_path,
        )

    plan = create_study_plan(
        user, "Python", date(2026, 12, 26), 15, TODAY, db_path=db_path
    )

    assert [item.date for item in plan.days] == [
        TODAY + timedelta(days=offset) for offset in range(7)
    ]
    assert [item.notions for item in plan.days[:5]] == [
        ["notion 0"], ["notion 1"], ["notion 2"], ["notion 3"], ["notion 4"]
    ]
    assert all(item.notions == [f"notion {index}" for index in range(7)] for item in plan.days[-2:])
    assert all(item.minutes == 15 for item in plan.days)
    assert all(sum(activity.minutes for activity in item.activities) == item.minutes for item in plan.days)


def test_no_mastery_data_returns_general_course_review_without_error(tmp_path):
    db_path = tmp_path / "planner.sqlite3"
    user = _user(db_path)

    plan = create_study_plan(
        user, "Python", date(2026, 12, 22), 30, TODAY, db_path=db_path
    )

    assert len(plan.days) == 3
    assert all(item.focus == "general_review" for item in plan.days)
    assert all(item.notions == [] for item in plan.days)
    assert [item.minutes for item in plan.days] == [30, 30, 30]
    assert not plan.has_results


def test_past_exam_date_is_rejected(tmp_path):
    user = _user(tmp_path / "planner.sqlite3")

    with pytest.raises(ValueError, match="past"):
        create_study_plan(
            user, "Python", date(2026, 12, 19), 30, TODAY,
            db_path=tmp_path / "planner.sqlite3",
        )


def test_invalid_exam_date_is_rejected(tmp_path):
    user = _user(tmp_path / "planner.sqlite3")

    with pytest.raises(ValueError, match="calendar date"):
        create_study_plan(
            user, "Python", "2026-12-24", 30, TODAY,  # type: ignore[arg-type]
            db_path=tmp_path / "planner.sqlite3",
        )


@pytest.mark.parametrize("minutes", [0, -1, True, 1.5])
def test_invalid_daily_minutes_are_rejected(tmp_path, minutes):
    db_path = tmp_path / "planner.sqlite3"
    user = _user(db_path)

    with pytest.raises(ValueError, match="positive integer"):
        create_study_plan(
            user,
            "Python",
            date(2026, 12, 22),
            minutes,
            TODAY,  # type: ignore[arg-type]
            db_path=db_path,
        )
