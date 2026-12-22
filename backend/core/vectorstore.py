"""Persistent ChromaDB storage and CLI for locally ingested course chunks."""

from __future__ import annotations

import argparse
import importlib.metadata
import logging
import math
from threading import Lock
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from uuid import NAMESPACE_URL, uuid5

import chromadb
from chromadb.api.models.Collection import Collection

from app.config import settings
from app.ingestion import CHUNK_OVERLAP, CHUNK_SIZE, IngestionError, ingest_pdf
from app.schemas import DocumentChunk, DocumentMetadata, DocumentType
from core.embeddings import embed_query, embed_texts
from core.hybrid import BM25Index, reciprocal_rank_fusion


COLLECTION_NAME = settings.collection_name
EXAM_COLLECTION_NAME = f"{COLLECTION_NAME}_exams"
CHROMA_PATH = Path(__file__).resolve().parents[1] / "data" / "chroma"
INDEX_BATCH_SIZE = 32

_collection: Collection | None = None
_exam_collection: Collection | None = None
_client: object | None = None
_client_lock = Lock()
_bm25_lock = Lock()
_bm25_index: BM25Index | None = None
_exam_bm25_index: BM25Index | None = None
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Hit:
    """A matching document chunk and its normalized similarity score."""

    chunk: DocumentChunk
    score: float
    vector_max_score: float | None = None


def _invalidate_bm25_cache() -> None:
    global _bm25_index, _exam_bm25_index
    with _bm25_lock:
        _bm25_index = None
        _exam_bm25_index = None


def close_client() -> None:
    """Close cached Chroma clients and release collection/index references."""
    global _client, _collection, _exam_collection
    global _bm25_index, _exam_bm25_index
    clients: dict[int, object] = {}
    if _client is not None:
        clients[id(_client)] = _client
    for collection in (_collection, _exam_collection):
        client = getattr(collection, "_client", None)
        if client is not None and callable(getattr(client, "close", None)):
            clients[id(client)] = client

    _collection = None
    _exam_collection = None
    _client = None
    _bm25_index = None
    _exam_bm25_index = None

    for client in clients.values():
        close = getattr(client, "close", None)
        if not callable(close):
            raise RuntimeError("Cached Chroma client does not expose close().")
        close()


def _get_bm25_index(document_type: DocumentType = "course") -> BM25Index:
    global _bm25_index, _exam_bm25_index
    if document_type not in {"course", "exam"}:
        raise ValueError("document_type must be 'course' or 'exam'.")
    with _bm25_lock:
        if document_type == "course":
            if _bm25_index is None:
                _bm25_index = BM25Index.build(
                    list_course_chunks(None, document_type="course")
                )
            return _bm25_index
        if _exam_bm25_index is None:
            _exam_bm25_index = BM25Index.build(
                list_course_chunks(None, document_type="exam")
            )
        return _exam_bm25_index


def _get_collection(document_type: DocumentType = "course") -> Collection:
    """Return the persistent collection for the requested document type."""
    global _collection, _exam_collection
    global _client
    if document_type not in {"course", "exam"}:
        raise ValueError("document_type must be 'course' or 'exam'.")
    if document_type == "course" and _collection is not None:
        return _collection
    if document_type == "exam" and _exam_collection is not None:
        return _exam_collection
    current = _collection if document_type == "course" else _exam_collection
    if current is None:
        with _client_lock:
            current = _collection if document_type == "course" else _exam_collection
            if current is None:
                try:
                    if _client is None:
                        _client = chromadb.PersistentClient(path=str(CHROMA_PATH))
                    collection_name = (
                        COLLECTION_NAME
                        if document_type == "course"
                        else EXAM_COLLECTION_NAME
                    )
                    current = _client.get_or_create_collection(
                        name=collection_name,
                        metadata={
                            "hnsw:space": "cosine",
                            "chunk_size": CHUNK_SIZE,
                            "chunk_overlap": CHUNK_OVERLAP,
                        },
                    )
                    if current.metadata.get("hnsw:space") != "cosine":
                        raise RuntimeError(
                            f"ChromaDB collection {collection_name!r} must use cosine distance."
                        )
                    if document_type == "course":
                        _collection = current
                    else:
                        _exam_collection = current
                except Exception:
                    logger.exception(
                        "ChromaDB initialization failed path=%s chromadb_version=%s",
                        CHROMA_PATH,
                        importlib.metadata.version("chromadb"),
                    )
                    _client = None
                    if document_type == "course":
                        _collection = None
                    else:
                        _exam_collection = None
                    raise
    if current is None:
        raise RuntimeError(
            f"ChromaDB collection for document_type={document_type!r} was not initialized."
        )
    return current


def index_chunks(chunks: Sequence[DocumentChunk]) -> int:
    """Embed and upsert chunks in bounded batches; return the number indexed."""
    if not chunks:
        return 0

    source_types: dict[str, set[DocumentType]] = defaultdict(set)
    for chunk in chunks:
        source_types[chunk.source].add(chunk.document_type)
    conflicting_sources = [
        source for source, types in source_types.items() if len(types) > 1
    ]
    if conflicting_sources:
        raise ValueError(
            "A document cannot be indexed as both course and exam in one batch: "
            + ", ".join(sorted(conflicting_sources))
        )

    _invalidate_bm25_cache()
    indexed = 0
    for document_type in ("course", "exam"):
        typed_chunks = [
            chunk for chunk in chunks if chunk.document_type == document_type
        ]
        if not typed_chunks:
            continue
        other_type: DocumentType = (
            "exam" if document_type == "course" else "course"
        )
        other_collection = _get_collection(other_type)
        for source in {chunk.source for chunk in typed_chunks}:
            other_collection.delete(where={"source": source})
        collection = _get_collection(document_type)
        replacement_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
        previous_ids: dict[tuple[str, str], set[str]] = {}
        for chunk in typed_chunks:
            replacement_ids[(chunk.course_name, chunk.source)].add(chunk.id)
        for course, source in replacement_ids:
            existing = collection.get(
                where=_combine_filters({"course_name": course, "source": source}),
                include=["metadatas"],
            )
            previous_ids[(course, source)] = set(existing["ids"])

        for start in range(0, len(typed_chunks), INDEX_BATCH_SIZE):
            batch = typed_chunks[start : start + INDEX_BATCH_SIZE]
            embeddings = embed_texts([chunk.content for chunk in batch])
            collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=[chunk.content for chunk in batch],
                embeddings=embeddings,
                metadatas=[_chunk_metadata(chunk) for chunk in batch],
            )
            indexed += len(batch)

        for key, old_ids in previous_ids.items():
            stale_ids = old_ids - replacement_ids[key]
            if stale_ids:
                collection.delete(ids=sorted(stale_ids))
    return indexed


def delete_document(doc: str) -> None:
    """Delete every indexed chunk whose source document matches ``doc``."""
    _invalidate_bm25_cache()
    for document_type in ("course", "exam"):
        _get_collection(document_type).delete(where={"source": doc})


def update_document_course(doc: str, course: str) -> int:
    _invalidate_bm25_cache()
    updated = 0
    for document_type in ("course", "exam"):
        collection = _get_collection(document_type)
        records = collection.get(where={"source": doc}, include=["metadatas"])
        ids = records["ids"]
        if ids:
            collection.update(
                ids=ids,
                metadatas=[
                    dict(metadata or {}, course_name=course)
                    for metadata in records["metadatas"]
                ],
            )
            updated += len(ids)
    return updated


def list_documents() -> list[tuple[str, str, int, int]]:
    """Return course, source, chunk count, and unique page count per document."""
    grouped: dict[tuple[str, str], tuple[int, set[int]]] = {}
    for document_type in ("course", "exam"):
        records = _get_collection(document_type).get(include=["metadatas"])
        for metadata in records["metadatas"] or []:
            course = str(metadata["course_name"])
            doc = str(metadata["source"])
            key = (course, doc)
            if key not in grouped:
                grouped[key] = (0, set())
            count, pages = grouped[key]
            pages.add(int(metadata["page_number"]))
            grouped[key] = (count + 1, pages)

    return [
        (course, doc, count, len(pages))
        for (course, doc), (count, pages) in sorted(grouped.items())
    ]


def list_course_chunks(
    course: str | None,
    doc: str | None = None,
    document_type: DocumentType = "course",
) -> list[DocumentChunk]:
    """Fetch course chunks directly, without similarity search or thresholds."""
    if document_type not in {"course", "exam"}:
        raise ValueError("document_type must be 'course' or 'exam'.")
    filters: dict[str, str] = {}
    if course is not None:
        filters["course_name"] = course
    if doc is not None:
        filters["source"] = doc
    records = _get_collection(document_type).get(
        where=_combine_filters(filters) if filters else None,
        include=["documents", "metadatas"],
    )
    chunks = [
        _document_chunk(chunk_id, content, metadata)
        for chunk_id, content, metadata in zip(
            records["ids"],
            records["documents"] or [],
            records["metadatas"] or [],
        )
    ]
    return sorted(
        chunks,
        key=lambda chunk: (chunk.source, chunk.page_number, chunk.id),
    )


def search(
    query: str,
    k: int,
    course: str | None = None,
    doc: str | None = None,
    document_type: DocumentType = "course",
) -> list[Hit]:
    """Rank chunks with vector similarity and optional BM25/RRF hybrid search.

    The returned ``Hit.score`` always remains vector similarity for citations
    and retrieval thresholds; RRF changes ranking only.
    """
    if k < 1:
        raise ValueError("k must be at least 1.")
    if document_type not in {"course", "exam"}:
        raise ValueError("document_type must be 'course' or 'exam'.")

    where: dict[str, str] = {}
    if course is not None:
        where["course_name"] = course
    if doc is not None:
        where["source"] = doc

    if not settings.hybrid_search_enabled:
        return _vector_search(query, k, where, document_type)
    return _hybrid_search(query, k, course, doc, where, document_type)


def _vector_search(
    query: str,
    k: int,
    where: dict[str, str],
    document_type: DocumentType = "course",
) -> list[Hit]:
    results = _get_collection(document_type).query(
        query_embeddings=[embed_query(query)],
        n_results=k,
        where=_combine_filters(where) if where else None,
        include=["documents", "metadatas", "distances"],
    )
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    hits = []
    for chunk_id, content, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):
        score = max(0.0, min(1.0, 1.0 - float(distance)))
        hits.append(
            Hit(
                chunk=_document_chunk(chunk_id, content, metadata),
                score=score,
            )
        )
    return hits


def _hybrid_search(
    query: str,
    k: int,
    course: str | None,
    doc: str | None,
    where: dict[str, str],
    document_type: DocumentType = "course",
) -> list[Hit]:
    index = _get_bm25_index(document_type)
    filtered_chunks = [
        chunk
        for chunk in index.chunks
        if (course is None or chunk.course_name == course)
        and (doc is None or chunk.source == doc)
    ]
    if not filtered_chunks:
        return []

    candidate_limit = min(len(filtered_chunks), max(k, 20))
    query_embedding = embed_query(query)
    results = _get_collection(document_type).query(
        query_embeddings=[query_embedding],
        n_results=candidate_limit,
        where=_combine_filters(where) if where else None,
        include=["documents", "metadatas", "distances"],
    )
    vector_chunks: dict[str, DocumentChunk] = {}
    vector_scores: dict[str, float] = {}
    vector_ids: list[str] = []
    for chunk_id, content, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        vector_ids.append(chunk_id)
        vector_chunks[chunk_id] = _document_chunk(chunk_id, content, metadata)
        vector_scores[chunk_id] = max(0.0, min(1.0, 1.0 - float(distance)))

    bm25_ids = index.rank(
        query,
        candidate_limit,
        course=course,
        doc=doc,
    )
    fused_ids = reciprocal_rank_fusion((vector_ids, bm25_ids))[:k]
    candidate_ids = list(dict.fromkeys((*vector_ids, *bm25_ids)))
    missing_embeddings = [chunk_id for chunk_id in candidate_ids if chunk_id not in vector_scores]
    if missing_embeddings:
        stored = _get_collection(document_type).get(
            ids=missing_embeddings,
            include=["embeddings"],
        )
        embeddings = stored.get("embeddings")
        if embeddings is not None:
            for chunk_id, embedding in zip(stored["ids"], embeddings):
                vector_scores[chunk_id] = _cosine_similarity(
                    query_embedding,
                    embedding,
                )

    vector_max_score = max(vector_scores.values(), default=0.0)
    chunks_by_id = {chunk.id: chunk for chunk in index.chunks}
    hits: list[Hit] = []
    for chunk_id, _rrf_score in fused_ids:
        chunk = vector_chunks.get(chunk_id) or chunks_by_id.get(chunk_id)
        if chunk is None:
            continue
        hits.append(
            Hit(
                chunk=chunk,
                score=vector_scores.get(chunk_id, 0.0),
                vector_max_score=vector_max_score,
            )
        )
    return hits


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) == 0:
        return 0.0
    dot_product = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot_product / (left_norm * right_norm)))


def _combine_filters(filters: dict[str, str]) -> dict[str, object]:
    """Combine equality filters using Chroma's explicit AND syntax."""
    if len(filters) == 1:
        return filters
    return {"$and": [{key: value} for key, value in filters.items()]}


def _chunk_metadata(chunk: DocumentChunk) -> dict[str, str | int]:
    """Convert chunk fields to Chroma-compatible scalar metadata."""
    metadata: dict[str, str | int] = {
        "document_id": chunk.document_id,
        "source": chunk.source,
        "course_name": chunk.course_name,
        "page_number": chunk.page_number,
        "document_type": chunk.document_type,
    }
    if chunk.chapter is not None:
        metadata["chapter"] = chunk.chapter
    return metadata


def _document_chunk(
    chunk_id: str, content: str, metadata: dict[str, str | int]
) -> DocumentChunk:
    """Reconstruct the J2 chunk schema from stored Chroma fields."""
    return DocumentChunk(
        id=chunk_id,
        document_id=str(metadata["document_id"]),
        content=content,
        page_number=int(metadata["page_number"]),
        course_name=str(metadata["course_name"]),
        chapter=str(metadata["chapter"]) if "chapter" in metadata else None,
        document_type=str(metadata["document_type"]),
        source=str(metadata["source"]),
    )


def _stable_chunks(
    chunks: list[DocumentChunk], document_id: str
) -> list[DocumentChunk]:
    """Give CLI-ingested chunks stable IDs so repeated PDF imports upsert."""
    occurrences: defaultdict[int, int] = defaultdict(int)
    stable: list[DocumentChunk] = []
    for chunk in chunks:
        page_index = occurrences[chunk.page_number]
        occurrences[chunk.page_number] += 1
        stable_id = str(
            uuid5(
                NAMESPACE_URL,
                f"studymind:{document_id}:{chunk.page_number}:{page_index}",
            )
        )
        stable.append(chunk.model_copy(update={"id": stable_id}))
    return stable


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index and search course PDFs.")
    commands = parser.add_subparsers(dest="command", required=True)

    index_parser = commands.add_parser("index", help="Index a PDF course.")
    index_parser.add_argument("pdf", type=Path, help="PDF file to ingest")
    index_parser.add_argument("--course", required=True, help="Course name")

    search_parser = commands.add_parser("search", help="Search indexed chunks.")
    search_parser.add_argument("query", help="Question or search text")
    search_parser.add_argument("-k", type=int, default=5, help="Number of results")
    search_parser.add_argument("--course", help="Restrict results to a course")
    search_parser.add_argument("--doc", help="Restrict results to a document")
    return parser


def main() -> None:
    """Run the index or search command."""
    args = _build_parser().parse_args()
    if args.command == "index":
        pdf_path = args.pdf.expanduser().resolve()
        document_id = str(uuid5(NAMESPACE_URL, f"studymind:{pdf_path}"))
        metadata = DocumentMetadata(
            document_id=document_id,
            source=pdf_path.name,
            course_name=args.course,
        )
        try:
            result = ingest_pdf(pdf_path, metadata)
        except IngestionError as exc:
            raise SystemExit(f"Échec de l'ingestion : {exc}") from exc
        indexed = index_chunks(_stable_chunks(result.chunks, document_id))
        print(f"{indexed} chunk(s) indexé(s) pour {pdf_path.name}.")
        for warning in result.warnings:
            print(f"Avertissement : {warning}")
        return

    hits = search(args.query, args.k, course=args.course, doc=args.doc)
    if not hits:
        print("Aucun résultat.")
        return
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        print(
            f"[{rank}] Document : {chunk.source}\n"
            f"Cours : {chunk.course_name}\n"
            f"Page : {chunk.page_number}\n"
            f"Score : {hit.score:.4f}\n"
            f"Texte :\n{chunk.content}\n"
        )


if __name__ == "__main__":
    main()
