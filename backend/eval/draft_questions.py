"""Draft J6 evaluation questions from sampled indexed chunks."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Sequence


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.vectorstore import _get_collection


def draft_from_collection(limit: int = 40, seed: int = 6) -> list[dict[str, object]]:
    """Create reviewable drafts without asserting unverified reference answers."""
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    collection = _get_collection()
    records = collection.get(include=["documents", "metadatas"])
    candidates: list[tuple[str, dict[str, object]]] = list(
        zip(records["documents"] or [], records["metadatas"] or [])
    )
    random.Random(seed).shuffle(candidates)

    drafts: list[dict[str, object]] = []
    seen: set[tuple[str, int]] = set()
    for number, (text, metadata) in enumerate(candidates, start=1):
        source = str(metadata["source"])
        page = int(metadata["page_number"])
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        excerpt = " ".join(str(text).split())
        excerpt = excerpt[:220]
        drafts.append(
            {
                "id": f"draft{len(drafts) + 1:03d}",
                "lang": "fr",
                "question": f"Quel contenu le cours présente-t-il à propos de « {excerpt[:90]} » ?",
                "expected_doc": source,
                "expected_pages": [page],
                "reference_answer": "",
                "answerable": True,
                "_manual_review": "Réécrire une question courte et fournir une réponse vérifiable.",
            }
        )
        if len(drafts) >= limit:
            break
    return drafts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Proposer des questions J6 à vérifier.")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    drafts = draft_from_collection(args.limit, args.seed)
    text = "\n".join(json.dumps(item, ensure_ascii=False) for item in drafts)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + ("\n" if text else ""), encoding="utf-8")
    else:
        print(text)
    print(
        f"{len(drafts)} brouillon(s) généré(s); vérification humaine requise.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
