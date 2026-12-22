"""List retrieval misses and answer-classification errors from eval JSON files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _doc_name(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _page_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _score_text(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"


def _was_refused(question: dict[str, Any]) -> bool:
    return question.get("status") == "refused" or question.get("refused") is True


def _was_answered(question: dict[str, Any]) -> bool:
    return question.get("status") == "evaluated" or question.get("refused") is False


def render_report(path: Path, report: dict[str, Any]) -> str:
    questions = report.get("questions")
    if not isinstance(questions, list):
        raise ValueError(f"{path}: missing questions array.")
    threshold = report.get("threshold")
    threshold_text = _score_text(threshold)
    answerable_misses: list[dict[str, Any]] = []
    false_refusals: list[dict[str, Any]] = []
    false_acceptances: list[dict[str, Any]] = []

    for item in questions:
        if not isinstance(item, dict):
            continue
        is_answerable = item.get("answerable") is True
        hits = item.get("retrieved_hits")
        if not isinstance(hits, list):
            hits = []
        top5 = hits[:5]

        if is_answerable:
            expected_doc = _doc_name(item.get("expected_doc"))
            expected_pages = item.get("expected_pages")
            if not isinstance(expected_pages, list):
                expected_pages = []
            expected_page_numbers = {
                page for page in (_page_number(value) for value in expected_pages)
                if page is not None
            }
            found = any(
                isinstance(hit, dict)
                and _doc_name(hit.get("doc", hit.get("source"))) == expected_doc
                and _page_number(hit.get("page", hit.get("page_number")))
                in expected_page_numbers
                for hit in top5
            )
            if not found:
                answerable_misses.append(item)
            if _was_refused(item):
                false_refusals.append(item)
        elif _was_answered(item):
            false_acceptances.append(item)

    lines = [
        f"=== {path} (seuil vectoriel : {threshold_text}) ===",
        "Répondables hors top 5 :",
    ]
    if not answerable_misses:
        lines.append("  (aucune)")
    for item in answerable_misses:
        expected_pages = ", ".join(map(str, item.get("expected_pages", []))) or "?"
        lines.append(
            f"  {item.get('id', '?')} | {item.get('question', '')} | "
            f"attendu : {item.get('expected_doc', '?')} p.{expected_pages}"
        )
        hits = item.get("retrieved_hits")
        top5 = hits[:5] if isinstance(hits, list) else []
        if not top5:
            lines.append("    top 5 : aucun passage")
        for hit in top5:
            if not isinstance(hit, dict):
                continue
            doc = hit.get("doc", hit.get("source", "?"))
            page = hit.get("page", hit.get("page_number", "?"))
            lines.append(
                f"    {doc} p.{page} score={_score_text(hit.get('score'))}"
            )

    lines.append("Faux refus :")
    if not false_refusals:
        lines.append("  (aucun)")
    for item in false_refusals:
        hits = item.get("retrieved_hits")
        scores = [
            float(hit["score"])
            for hit in hits[:5]
            if isinstance(hit, dict)
            and isinstance(hit.get("score"), (int, float))
        ] if isinstance(hits, list) else []
        best_score = max(scores) if scores else None
        lines.append(
            f"  {item.get('id', '?')} | {item.get('question', '')} | "
            f"meilleur score vectoriel : {_score_text(best_score)} "
            f"(seuil : {threshold_text})"
        )

    lines.append("Fausses acceptations :")
    if not false_acceptances:
        lines.append("  (aucune)")
    lines.extend(
        f"  {item.get('id', '?')} | {item.get('question', '')}"
        for item in false_acceptances
    )
    return "\n".join(lines)


def _load_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8-sig") as source:
        report = json.load(source)
    if not isinstance(report, dict):
        raise ValueError(f"{path}: expected a JSON object.")
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect misses in existing evaluation JSON reports."
    )
    parser.add_argument("--a", type=Path, required=True, help="First eval JSON.")
    parser.add_argument("--b", type=Path, help="Optional second eval JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in (args.a, args.b):
        if path is None:
            continue
        try:
            report = _load_report(path)
            output = render_report(path, report)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"Erreur : {exc}", file=sys.stderr)
            return 2
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
