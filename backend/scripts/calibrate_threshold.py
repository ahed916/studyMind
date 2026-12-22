"""Calibrate a retrieval similarity threshold against a labeled JSONL dataset."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from core.vectorstore import Hit, search


DATASET_PATH = BACKEND_DIR / "eval" / "calibration.jsonl"
RESULT_COUNT = 5
_REQUIRED_FIELDS = {
    "id",
    "lang",
    "question",
    "type",
    "expected_doc",
    "expected_pages",
    "reference_answer",
}


@dataclass(frozen=True)
class CalibrationQuestion:
    """A validated reference question loaded from the calibration dataset."""

    id: str
    lang: str
    question: str
    type: str
    expected_doc: str | None
    expected_pages: tuple[int, ...]
    reference_answer: str | None


@dataclass(frozen=True)
class QuestionResult:
    """Retrieval results and the best similarity score for one question."""

    question: CalibrationQuestion
    hits: tuple[Hit, ...]
    best_score: float | None
    recalled_at_5: bool | None


@dataclass(frozen=True)
class ThresholdMetrics:
    """Binary classification metrics for one similarity threshold."""

    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    false_acceptance_rate: float
    false_rejection_rate: float

    @property
    def balanced_accuracy(self) -> float:
        """Return the mean of in-scope recall and out-of-scope specificity."""
        specificity = _ratio(
            self.true_negatives,
            self.true_negatives + self.false_positives,
        )
        return (self.recall + specificity) / 2.0


def load_dataset(path: Path = DATASET_PATH) -> list[CalibrationQuestion]:
    """Load and validate calibration questions from a JSON Lines file."""
    questions: list[CalibrationQuestion] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            if not line.strip():
                raise ValueError(f"Empty JSONL line at {path}:{line_number}.")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc.msg}."
                ) from exc
            if not isinstance(record, dict) or set(record) != _REQUIRED_FIELDS:
                raise ValueError(
                    f"Unexpected fields at {path}:{line_number}; "
                    f"expected {sorted(_REQUIRED_FIELDS)}."
                )

            question = _validate_record(record, path, line_number)
            if question.id in seen_ids:
                raise ValueError(f"Duplicate question id {question.id!r} in {path}.")
            seen_ids.add(question.id)
            questions.append(question)

    if not questions:
        raise ValueError(f"The calibration dataset is empty: {path}.")
    if not any(item.type == "in_scope" for item in questions):
        raise ValueError("The dataset must contain at least one in-scope question.")
    if not any(item.type == "out_of_scope" for item in questions):
        raise ValueError("The dataset must contain at least one out-of-scope question.")
    return questions


def _validate_record(
    record: dict[str, object], path: Path, line_number: int
) -> CalibrationQuestion:
    """Validate one decoded JSON object and convert it to a typed question."""
    question_id = record["id"]
    lang = record["lang"]
    prompt = record["question"]
    kind = record["type"]
    expected_doc = record["expected_doc"]
    expected_pages = record["expected_pages"]
    reference_answer = record["reference_answer"]

    if not isinstance(question_id, str) or not question_id:
        raise ValueError(f"Invalid id at {path}:{line_number}.")
    if not isinstance(lang, str) or not lang:
        raise ValueError(f"Invalid lang at {path}:{line_number}.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Invalid question at {path}:{line_number}.")
    if not isinstance(kind, str) or kind not in {"in_scope", "out_of_scope"}:
        raise ValueError(f"Invalid type at {path}:{line_number}.")
    if not isinstance(expected_pages, list) or any(
        isinstance(page, bool) or not isinstance(page, int) or page < 1
        for page in expected_pages
    ):
        raise ValueError(f"Invalid expected_pages at {path}:{line_number}.")

    if kind == "in_scope":
        if (
            not isinstance(expected_doc, str)
            or not expected_doc
            or not expected_pages
            or not isinstance(reference_answer, str)
            or not reference_answer.strip()
        ):
            raise ValueError(f"Incomplete in-scope record at {path}:{line_number}.")
    elif (
        expected_doc is not None
        or expected_pages
        or reference_answer is not None
    ):
        raise ValueError(f"Out-of-scope record has references at {path}:{line_number}.")

    return CalibrationQuestion(
        id=question_id,
        lang=lang,
        question=prompt,
        type=kind,
        expected_doc=expected_doc if isinstance(expected_doc, str) else None,
        expected_pages=tuple(expected_pages),
        reference_answer=(
            reference_answer if isinstance(reference_answer, str) else None
        ),
    )


def retrieve_questions(
    questions: Sequence[CalibrationQuestion],
) -> list[QuestionResult]:
    """Search each question and compute its provisional Recall@5 result."""
    results: list[QuestionResult] = []
    for question in questions:
        document_filter = (
            question.expected_doc if question.type == "in_scope" else None
        )
        hits = tuple(
            search(
                question.question,
                RESULT_COUNT,
                doc=document_filter,
            )
        )
        best_score = max((hit.score for hit in hits), default=None)
        recalled = None
        if question.type == "in_scope":
            recalled = any(
                hit.chunk.source == question.expected_doc
                and hit.chunk.page_number in question.expected_pages
                for hit in hits
            )
        results.append(
            QuestionResult(
                question=question,
                hits=hits,
                best_score=best_score,
                recalled_at_5=recalled,
            )
        )
    return results


def candidate_thresholds(
    results: Sequence[QuestionResult],
    configured_threshold: float | None = None,
) -> list[float]:
    """Generate score-derived thresholds, plus an optional configured value."""
    observed = sorted(
        {result.best_score for result in results if result.best_score is not None}
    )
    if not observed:
        return [configured_threshold] if configured_threshold is not None else []

    candidates = {0.0, 1.0, *observed}
    candidates.update(
        (left + right) / 2.0 for left, right in zip(observed, observed[1:])
    )
    if configured_threshold is not None:
        candidates.add(configured_threshold)
    return sorted(candidates)


def calculate_metrics(
    results: Sequence[QuestionResult], threshold: float
) -> ThresholdMetrics:
    """Calculate classification metrics, treating missing hits as rejected."""
    true_positives = false_positives = 0
    true_negatives = false_negatives = 0
    for result in results:
        accepted = (
            result.best_score is not None and result.best_score >= threshold
        )
        is_positive = result.question.type == "in_scope"
        if is_positive and accepted:
            true_positives += 1
        elif is_positive:
            false_negatives += 1
        elif accepted:
            false_positives += 1
        else:
            true_negatives += 1

    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    false_acceptance_rate = _ratio(
        false_positives, false_positives + true_negatives
    )
    false_rejection_rate = _ratio(
        false_negatives, true_positives + false_negatives
    )
    return ThresholdMetrics(
        threshold=threshold,
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        false_acceptance_rate=false_acceptance_rate,
        false_rejection_rate=false_rejection_rate,
    )


def _ratio(numerator: int, denominator: int) -> float:
    """Return a ratio, using zero when its denominator is empty."""
    return numerator / denominator if denominator else 0.0


def select_best_threshold(
    results: Sequence[QuestionResult],
    thresholds: Sequence[float],
) -> ThresholdMetrics | None:
    """Select the candidate maximizing balanced accuracy, then recall."""
    if not thresholds or not any(
        result.best_score is not None for result in results
    ):
        return None
    metrics = [calculate_metrics(results, threshold) for threshold in thresholds]
    return max(
        metrics,
        key=lambda item: (
            item.balanced_accuracy,
            item.recall,
            item.precision,
            -item.threshold,
        ),
    )


def calculate_recall_at_5(
    results: Sequence[QuestionResult],
) -> tuple[int, int, list[str], float]:
    """Return recalled count, in-scope count, missed IDs, and Recall@5."""
    in_scope = [result for result in results if result.question.type == "in_scope"]
    missed = [
        result.question.id
        for result in in_scope
        if result.recalled_at_5 is not True
    ]
    recalled = len(in_scope) - len(missed)
    return recalled, len(in_scope), missed, _ratio(recalled, len(in_scope))


def _format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def print_report(results: Sequence[QuestionResult]) -> None:
    """Print score distributions, threshold metrics, and individual outcomes."""
    in_scope_scores = [
        result.best_score
        for result in results
        if result.question.type == "in_scope" and result.best_score is not None
    ]
    out_scope_scores = [
        result.best_score
        for result in results
        if result.question.type == "out_of_scope"
        and result.best_score is not None
    ]
    print("Distribution des meilleurs scores (similarité, entre 0 et 1)")
    for label, scores in (
        ("In-scope", in_scope_scores),
        ("Out-of-scope", out_scope_scores),
    ):
        if scores:
            print(
                f"  {label}: n={len(scores)}, "
                f"min={min(scores):.4f}, max={max(scores):.4f}, "
                f"moyenne={sum(scores) / len(scores):.4f}"
            )
        else:
            print(f"  {label}: aucun résultat de recherche")

    thresholds = candidate_thresholds(results, settings.retrieval_threshold)
    metrics = [calculate_metrics(results, threshold) for threshold in thresholds]
    print("\nComparaison des seuils candidats")
    if metrics:
        print(
            "  Seuil    TP  FP  TN  FN  Precision  Recall  "
            "Fausses acceptations  Faux refus  Exactitude équilibrée"
        )
        for item in metrics:
            print(
                f"  {item.threshold:0.4f}    "
                f"{item.true_positives:2d}  {item.false_positives:2d}  "
                f"{item.true_negatives:2d}  {item.false_negatives:2d}  "
                f"{_format_percent(item.precision):>9}  "
                f"{_format_percent(item.recall):>6}  "
                f"{_format_percent(item.false_acceptance_rate):>20}  "
                f"{_format_percent(item.false_rejection_rate):>10}  "
                f"{_format_percent(item.balanced_accuracy):>21}"
            )
    else:
        print("  Aucun score observé : impossible de proposer un seuil calibré.")

    best = select_best_threshold(results, thresholds)
    print("\nSeuil proposé")
    if best is None:
        print("  Aucun seuil proposé faute de score de recherche exploitable.")
    else:
        print(
            f"  {best.threshold:.4f} — meilleur équilibre observé entre "
            f"rappel ({_format_percent(best.recall)}) et taux de fausses "
            f"acceptations ({_format_percent(best.false_acceptance_rate)}). "
            "À égalité, le choix favorise le rappel."
        )
    if settings.retrieval_threshold is not None:
        print(
            f"  Seuil configuré (RETRIEVAL_THRESHOLD) : "
            f"{settings.retrieval_threshold:.4f}"
        )

    print("\nRésultats individuels")
    for result in results:
        score = (
            f"{result.best_score:.4f}"
            if result.best_score is not None
            else "aucun"
        )
        top_hits = ", ".join(
            f"{hit.chunk.source}:p.{hit.chunk.page_number} ({hit.score:.4f})"
            for hit in result.hits
        ) or "aucun résultat"
        recall = (
            f", Recall@5={'oui' if result.recalled_at_5 else 'non'}"
            if result.recalled_at_5 is not None
            else ""
        )
        print(
            f"  {result.question.id} [{result.question.type}] "
            f"score={score}{recall}; top-{RESULT_COUNT}: {top_hits}"
        )

    recalled, total, missed, recall = calculate_recall_at_5(results)
    print(f"\nRecall@5 provisoire : {recalled}/{total} ({_format_percent(recall)})")
    print(
        "  Questions in-scope non retrouvées : "
        + (", ".join(missed) if missed else "aucune")
    )
    print(
        "\nLimites : dataset de petite taille (20 questions) et un seul cours "
        "actuellement indexé. Ce résultat est provisoire et ne remplace pas "
        "l’évaluation complète de J6."
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrer le seuil de similarité sur le dataset de référence."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Chemin du JSONL (par défaut : backend/eval/calibration.jsonl).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Load the dataset, run local retrieval, and print the calibration report."""
    args = _build_parser().parse_args(argv)
    dataset_path = args.dataset
    if not dataset_path.is_absolute():
        dataset_path = BACKEND_DIR / dataset_path
    questions = load_dataset(dataset_path)
    results = retrieve_questions(questions)
    print_report(results)


if __name__ == "__main__":
    main()
