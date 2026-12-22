"""Deterministic day-by-day revision plans based on stored mastery."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from app.schemas import StudyPlanActivity, StudyPlanDay, StudyPlanResponse
from core.mastery import get_due_notions, get_weak_topics

_MINUTES_PER_NOTION = 15


def _activities(minutes: int) -> list[StudyPlanActivity]:
    names = ("relecture", "quiz", "correction")
    durations = [minutes // 3] * 3
    for index in range(minutes % 3):
        durations[index] += 1
    return [
        StudyPlanActivity(activity=name, minutes=duration)
        for name, duration in zip(names, durations)
        if duration
    ]


def create_study_plan(
    user: str,
    course: str,
    exam_date: date,
    minutes_per_day: int,
    today: date | None = None,
    *,
    db_path: str | Path | None = None,
) -> StudyPlanResponse:
    """Create one balanced revision item per calendar day through the exam."""
    if not isinstance(user, str) or not user.strip():
        raise ValueError("user must not be empty.")
    if not isinstance(course, str) or not course.strip():
        raise ValueError("course must not be empty.")
    if type(exam_date) is not date:
        raise ValueError("exam_date must be a calendar date.")
    if today is None:
        today = date.today()
    if type(today) is not date:
        raise ValueError("today must be a calendar date.")
    if isinstance(minutes_per_day, bool) or not isinstance(minutes_per_day, int):
        raise ValueError("minutes_per_day must be a positive integer.")
    if minutes_per_day < 1:
        raise ValueError("minutes_per_day must be a positive integer.")
    if exam_date < today:
        raise ValueError("exam_date cannot be in the past.")

    due_at = datetime.combine(today, time.max, tzinfo=timezone.utc)
    due_topics = get_due_notions(user, course, due_at, db_path=db_path)
    weak_topics = get_weak_topics(user, course, limit=None, db_path=db_path)

    due_notion_keys = {topic["notion"] for topic in due_topics}
    def priority(topic: dict) -> tuple:
        is_overdue = topic["notion"] in due_notion_keys
        due_date = datetime.fromisoformat(topic["due_at"])
        if is_overdue or topic["mastery"] < 0.5:
            return (0, 0 if is_overdue else 1, topic["mastery"], due_date, topic["notion"])
        if due_date.date() <= exam_date:
            return (1, due_date, topic["mastery"], topic["notion"])
        return (2, due_date, topic["mastery"], topic["notion"])

    prioritized_topics = sorted(weak_topics, key=priority)
    prioritized = [topic["notion"] for topic in prioritized_topics]

    day_count = (exam_date - today).days + 1
    dates = [today + timedelta(days=offset) for offset in range(day_count)]
    minutes_per_notion = min(_MINUTES_PER_NOTION, minutes_per_day)
    remaining = list(prioritized)
    days: list[StudyPlanDay] = []
    for index, day in enumerate(dates):
        is_global_review = index >= max(0, len(dates) - 2)
        if is_global_review:
            notions = prioritized.copy()
        else:
            capacity = max(1, minutes_per_day // minutes_per_notion)
            notions = remaining[:capacity]
            del remaining[:capacity]
            if not notions and prioritized:
                mastered = [
                    topic["notion"]
                    for topic in prioritized_topics
                    if topic["mastery"] >= 0.5
                ]
                notions = mastered[:capacity] or prioritized[:capacity]
        days.append(
            StudyPlanDay(
                date=day,
                minutes=minutes_per_day,
                focus=(
                    "general_review"
                    if is_global_review or not prioritized
                    else "notions" if notions else "consolidation"
                ),
                notions=notions,
                activities=_activities(minutes_per_day),
            )
        )

    return StudyPlanResponse(
        course=course,
        exam_date=exam_date,
        minutes_per_day=minutes_per_day,
        has_results=bool(prioritized),
        days=days,
    )
