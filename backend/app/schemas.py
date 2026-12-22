"""Typed data structures used by the document ingestion pipeline."""

from datetime import date, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


DocumentType = Literal["course", "exam"]


class DocumentMetadata(BaseModel):
    """Metadata shared by every chunk belonging to one PDF."""

    document_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    source: str = Field(min_length=1)
    course_name: str = Field(min_length=1)
    chapter: str | None = None
    document_type: DocumentType = "course"


class DocumentChunk(BaseModel):
    """A text chunk whose content comes from exactly one PDF page."""

    id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)
    document_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    course_name: str = Field(min_length=1)
    chapter: str | None = None
    document_type: DocumentType
    source: str = Field(min_length=1)


class IngestionResult(BaseModel):
    """Extraction summary and page-scoped chunks for one PDF."""

    metadata: DocumentMetadata
    pages_extracted: int
    pages_with_text: int
    empty_page_numbers: list[int]
    chunks: list[DocumentChunk]
    warnings: list[str] = Field(default_factory=list)


class RagCitation(BaseModel):
    """One citation backed by an actually retrieved passage."""

    doc: str = Field(min_length=1)
    course: str = Field(min_length=1)
    page: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)


class RagAnswer(BaseModel):
    """Typed result returned by the RAG answer function."""

    answer: str
    citations: list[RagCitation] = Field(default_factory=list)
    found: bool
    uncited: bool
    latency_ms: float = Field(ge=0.0)


QuizQuestionType = Literal["mcq", "short"]


class QuizSource(BaseModel):
    """Source location of a quiz question in an indexed course document."""

    doc: str = Field(min_length=1)
    page: int = Field(ge=1)


class QuizQuestion(BaseModel):
    """A schema-checked multiple-choice or short-answer quiz question."""

    type: QuizQuestionType
    question: str = Field(min_length=1)
    choices: list[str] | None = None
    correct_answer: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    source: QuizSource
    notion: str | None = None

    @model_validator(mode="after")
    def validate_answer_shape(self) -> "QuizQuestion":
        if not self.correct_answer.strip():
            raise ValueError("The correct answer cannot be empty.")
        if self.type == "mcq":
            if self.choices is None or len(self.choices) != 4:
                raise ValueError("MCQ questions must have exactly four choices.")
            if any(not choice.strip() for choice in self.choices):
                raise ValueError("MCQ choices cannot be empty.")
            if len(set(self.choices)) != 4:
                raise ValueError("MCQ choices must be distinct.")
            if self.correct_answer not in self.choices:
                raise ValueError("The correct answer must be one of the choices.")
        elif self.choices is not None:
            raise ValueError("Short-answer questions must have choices=None.")
        return self


class Quiz(BaseModel):
    """Generated quiz and observable generation statistics."""

    course: str | None = None
    doc: str | None = None
    lang: str = Field(min_length=1)
    questions: list[QuizQuestion]
    stats: dict[str, Any] = Field(default_factory=dict)


class GradeSource(BaseModel):
    """Source location used to support a grading judgment."""

    doc: str = Field(min_length=1)
    page: int = Field(ge=1)


class GradePointAssessment(BaseModel):
    """Model assessment of one expected-answer key point."""

    point: str = Field(min_length=1)
    status: Literal["present", "partial", "missing", "contradicted"]
    student_span: str = ""
    student_span_verified: bool = False
    quote: str = ""
    quote_verified: bool = False
    label_downgraded: bool = False


class Grade(BaseModel):
    """A passage-grounded score and feedback for one student answer."""

    score: float | None = Field(default=None, ge=0.0, le=10.0)
    max_score: Literal[10] = 10
    correct_points: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    contradicted_points: list[str] = Field(default_factory=list)
    point_assessments: list[GradePointAssessment] = Field(default_factory=list)
    expected_answer: str = ""
    feedback: str = ""
    quote: str = ""
    quote_verified: bool = False
    sources: list[GradeSource] = Field(default_factory=list)
    status: Literal["graded", "empty", "no_reference", "error"]
    grading_latency_ms: float = Field(default=0.0, ge=0.0)
    retries: int = Field(default=0, ge=0)
    done_reason_counts: dict[str, int] = Field(default_factory=dict)
    leniency_cap_applied: bool = False
    labels_downgraded: int = Field(default=0, ge=0)
    downgraded_labels: list[str] = Field(default_factory=list)

    @field_validator("score", mode="before")
    @classmethod
    def clamp_score(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, min(10.0, value))
        return value

    @model_validator(mode="after")
    def validate_status_score_and_quote(self) -> "Grade":
        if self.status == "graded" and not self.quote.strip():
            raise ValueError("A graded result requires a supporting quote.")
        if self.status == "error" and self.score is not None:
            raise ValueError("An error result cannot have a score.")
        if self.status != "error" and self.score is None:
            raise ValueError("A non-error result requires a score.")
        return self


class WeakTopic(BaseModel):
    notion: str = Field(min_length=1)
    box: int = Field(ge=1, le=5)
    due_at: datetime
    attempts: int = Field(ge=0)
    correct: int = Field(ge=0)
    mastery: float = Field(ge=0.0, le=1.0)
    last_score: float | None = Field(default=None, ge=0.0, le=1.0)


class WeakTopicsResponse(BaseModel):
    course: str = Field(min_length=1)
    topics: list[WeakTopic]


class StudyPlanRequest(BaseModel):
    course: str = Field(min_length=1)
    exam_date: date
    minutes_per_day: int = Field(gt=0, le=1440)


class StudyPlanActivity(BaseModel):
    activity: Literal["relecture", "quiz", "correction"]
    minutes: int = Field(gt=0)


class StudyPlanDay(BaseModel):
    date: date
    minutes: int = Field(gt=0)
    focus: Literal["notions", "consolidation", "general_review"]
    notions: list[str] = Field(default_factory=list)
    activities: list[StudyPlanActivity] = Field(default_factory=list)


class StudyPlanResponse(BaseModel):
    course: str = Field(min_length=1)
    exam_date: date
    minutes_per_day: int = Field(gt=0)
    has_results: bool
    days: list[StudyPlanDay]
