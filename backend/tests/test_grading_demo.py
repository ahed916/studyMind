from app.schemas import Grade
from scripts.grading_demo import _is_in_band, _manual_check, _summarize


def _case(status: str, score: float | None, minimum: float, maximum: float):
    return {
        "_grade": Grade(score=score, status=status),
        "expected_score_band": {"min": minimum, "max": maximum},
    }


def test_errors_are_not_counted_as_in_band():
    assert not _is_in_band(_case("error", None, 0, 3))


def test_expected_empty_answer_can_be_in_band():
    assert _is_in_band(_case("empty", 0, 0, 0))


def test_error_is_displayed_without_a_numeric_grade(tmp_path):
    case = _case("error", None, 0, 3)
    case.update(
        {
            "case_id": "bad-json",
            "category": "wrong_keyword_heavy",
            "question": "Question?",
            "student_answer": "Answer.",
            "_passage_text": "Passage.",
        }
    )
    path = tmp_path / "manual.md"

    _manual_check(path, [case])

    output = path.read_text(encoding="utf-8")
    assert "ERROR (no grade)" in output
    assert "0/10" not in output


def test_category_mean_excludes_error_scores():
    cases = [
        {
            "case_id": "valid",
            "category": "correct",
            "expected_score_band": {"min": 8, "max": 10},
            "_grade": Grade(score=10, status="graded", quote="Q"),
        },
        {
            "case_id": "failed",
            "category": "correct",
            "expected_score_band": {"min": 8, "max": 10},
            "_grade": Grade(score=None, status="error"),
        },
    ]

    summary = _summarize(cases)

    assert summary["in_band_by_category"]["correct"] == {
        "count": 2,
        "graded_count": 1,
        "error_count": 1,
        "in_band": 1,
        "mean_score": 10.0,
    }
