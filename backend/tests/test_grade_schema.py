import pytest
from pydantic import ValidationError

from app.schemas import Grade


@pytest.mark.parametrize(("score", "expected"), [(-2, 0), (12, 10)])
def test_grade_clamps_score(score, expected):
    grade = Grade.model_validate(
        {
            "score": score,
            "status": "empty",
        }
    )

    assert grade.score == expected


def test_graded_grade_requires_quote():
    with pytest.raises(ValidationError, match="supporting quote"):
        Grade.model_validate({"score": 8, "status": "graded"})


def test_graded_grade_accepts_verified_quote():
    grade = Grade.model_validate(
        {
            "score": 8,
            "status": "graded",
            "quote": "The passage says this.",
            "quote_verified": True,
            "sources": [{"doc": "cours.pdf", "page": 2}],
        }
    )

    assert grade.max_score == 10
    assert grade.sources[0].page == 2


def test_error_grade_requires_a_null_score():
    grade = Grade.model_validate(
        {
            "score": None,
            "status": "error",
        }
    )
    assert grade.score is None

    with pytest.raises(ValidationError, match="cannot have a score"):
        Grade.model_validate({"score": 0, "status": "error"})
