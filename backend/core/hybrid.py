"""Local BM25 ranking and deterministic reciprocal-rank fusion."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from app.schemas import DocumentChunk


RRF_K = 60
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return _TOKEN_PATTERN.findall(ascii_text)


@dataclass(frozen=True)
class BM25Index:
    chunks: tuple[DocumentChunk, ...]
    tokenized_documents: tuple[tuple[str, ...], ...]
    document_frequencies: dict[str, int]
    average_length: float

    @classmethod
    def build(cls, chunks: Sequence[DocumentChunk]) -> "BM25Index":
        chunk_tuple = tuple(chunks)
        tokenized = tuple(tuple(tokenize(chunk.content)) for chunk in chunk_tuple)
        frequencies: Counter[str] = Counter()
        for document in tokenized:
            frequencies.update(set(document))
        lengths = [len(document) for document in tokenized]
        average_length = sum(lengths) / len(lengths) if lengths else 0.0
        return cls(
            chunks=chunk_tuple,
            tokenized_documents=tokenized,
            document_frequencies=dict(frequencies),
            average_length=average_length,
        )

    def rank(
        self,
        query: str,
        limit: int,
        *,
        course: str | None = None,
        doc: str | None = None,
    ) -> list[str]:
        terms = tokenize(query)
        if not terms or limit < 1:
            return []

        corpus_size = len(self.chunks)
        if corpus_size == 0:
            return []
        term_counts = Counter(terms)
        scores: list[tuple[float, str]] = []
        for chunk, tokens in zip(self.chunks, self.tokenized_documents):
            if course is not None and chunk.course_name != course:
                continue
            if doc is not None and chunk.source != doc:
                continue
            frequencies = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for term, query_frequency in term_counts.items():
                term_frequency = frequencies.get(term, 0)
                if term_frequency == 0:
                    continue
                document_frequency = self.document_frequencies.get(term, 0)
                inverse_frequency = math.log(
                    1.0
                    + (corpus_size - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = term_frequency + 1.5 * (
                    1.0
                    - 0.75
                    + 0.75 * length / max(self.average_length, 1.0)
                )
                score += (
                    inverse_frequency
                    * term_frequency
                    * 2.5
                    / denominator
                    * min(query_frequency, 2)
                )
            if score > 0.0:
                scores.append((score, chunk.id))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [chunk_id for _, chunk_id in scores[:limit]]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    if k < 1:
        raise ValueError("k must be at least 1.")
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    order = 0
    for ranking in rankings:
        seen: set[str] = set()
        rank = 0
        for item in ranking:
            if item in seen:
                continue
            seen.add(item)
            rank += 1
            if item not in first_seen:
                first_seen[item] = order
                order += 1
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(
        scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]], item[0]),
    )
