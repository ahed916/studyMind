import time
import uuid

import chromadb
import pytest

from app.schemas import DocumentChunk
from core import vectorstore
from core.hybrid import reciprocal_rank_fusion, tokenize
from core.vectorstore import (
    Hit,
    _stable_chunks,
    delete_document,
    index_chunks,
    list_course_chunks,
    list_documents,
    search,
)


@pytest.fixture
def collection(monkeypatch, tmp_path):
    monkeypatch.setattr(vectorstore, "CHROMA_PATH", tmp_path / "chroma")
    monkeypatch.setattr(vectorstore, "_client", None)
    monkeypatch.setattr(vectorstore, "_exam_collection", None)
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_or_create_collection(
        name=f"courses-{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"},
    )
    monkeypatch.setattr(vectorstore, "_client", client)
    monkeypatch.setattr(vectorstore, "_collection", collection)
    return collection


def test_concurrent_list_documents_uses_one_safe_client(collection):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(lambda _index: list_documents(), range(10)))
    assert results == [[] for _ in range(10)]


def _chunk(
    chunk_id,
    source="course.pdf",
    course="Python",
    page=1,
    content="Les boucles for parcourent une séquence.",
):
    return DocumentChunk(
        id=chunk_id,
        document_id=f"id-{source}",
        content=content,
        page_number=page,
        course_name=course,
        chapter=None,
        document_type="course",
        source=source,
    )


def test_index_chunks_upserts_multiple_chunks(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    chunks = [_chunk("one"), _chunk("two", page=2)]

    assert index_chunks(chunks) == 2
    assert collection.count() == 2
    stored = collection.get(include=["documents"])
    assert sorted(stored["documents"]) == sorted(chunk.content for chunk in chunks)


def test_search_course_filter_never_returns_another_course(collection, monkeypatch):
    monkeypatch.setattr(vectorstore, "embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(vectorstore, "embed_query", lambda query: [1.0, 0.0])
    index_chunks([_chunk("a", source="a.pdf", course="Cours A"), _chunk("b", source="b.pdf", course="Cours B")])

    hits = search("contenu", 10, course="Cours A")

    assert hits
    assert {hit.chunk.course_name for hit in hits} == {"Cours A"}


def test_reindexing_same_chunks_does_not_create_duplicates(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    chunks = [_chunk("one"), _chunk("two", page=2)]

    index_chunks(chunks)
    index_chunks(chunks)

    assert collection.count() == 2


def test_reingesting_document_replaces_random_chunk_ids(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    original = _chunk("random-first", content="Version initiale.")
    reingested = _chunk("random-second", content="Version mise à jour.")

    index_chunks([original])
    index_chunks([reingested])

    stored = collection.get(include=["documents"])
    assert collection.count() == 1
    assert stored["ids"] == ["random-second"]
    assert stored["documents"] == ["Version mise à jour."]


def test_reingested_document_uses_stable_cli_ids(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    first = _stable_chunks([_chunk("random-first")], "stable-document")
    second = _stable_chunks([_chunk("random-second")], "stable-document")

    index_chunks(first)
    index_chunks(second)

    assert first[0].id == second[0].id
    assert collection.count() == 1


def test_indexing_is_batched(collection, monkeypatch):
    batch_sizes = []

    def fake_embed(texts):
        batch_sizes.append(len(texts))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(vectorstore, "embed_texts", fake_embed)
    chunks = [_chunk(f"id-{index}") for index in range(70)]

    assert index_chunks(chunks) == 70
    assert batch_sizes == [32, 32, 6]


def test_delete_document_preserves_other_documents(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    index_chunks([_chunk("one"), _chunk("other", source="other.pdf")])

    delete_document("course.pdf")

    records = collection.get(include=["metadatas"])
    assert collection.count() == 1
    assert records["metadatas"][0]["source"] == "other.pdf"


def test_list_documents_counts_chunks_and_unique_pages(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    index_chunks(
        [
            _chunk("one", page=1),
            _chunk("two", page=1, content="Autre chunk de la page un."),
            _chunk("three", page=2),
            _chunk("four", source="second.pdf", page=4),
        ]
    )

    assert list_documents() == [
        ("Python", "course.pdf", 3, 2),
        ("Python", "second.pdf", 1, 1),
    ]


def test_list_course_chunks_fetches_directly_with_course_and_doc_filters(
    collection, monkeypatch
):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    index_chunks(
        [
            _chunk("python-1", page=1),
            _chunk("python-2", page=2),
            _chunk("other-doc", source="other.pdf"),
            _chunk("other-course", course="Math"),
        ]
    )

    result = list_course_chunks("Python", doc="course.pdf")

    assert [chunk.id for chunk in result] == ["python-1", "python-2"]
    assert [chunk.page_number for chunk in result] == [1, 2]


def test_list_course_chunks_can_read_across_courses(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    index_chunks(
        [
            _chunk("python", course="Python"),
            _chunk("machine-learning", course="Machine Learning"),
        ]
    )

    result = list_course_chunks(None)

    assert {chunk.course_name for chunk in result} == {
        "Python",
        "Machine Learning",
    }


def test_search_returns_hits_and_similarity_score(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    index_chunks([_chunk("one")])

    hits = search("boucle for", 3)

    assert len(hits) == 1
    assert isinstance(hits[0], Hit)
    assert hits[0].chunk.id == "one"
    assert hits[0].chunk.source == "course.pdf"
    assert hits[0].score == pytest.approx(1.0)


def test_search_filters_by_course(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    index_chunks(
        [
            _chunk("python", course="Python"),
            _chunk("math", course="Mathématiques"),
        ]
    )

    hits = search("question", 5, course="Mathématiques")

    assert [hit.chunk.id for hit in hits] == ["math"]


def test_search_filters_by_document(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    index_chunks(
        [
            _chunk("one", source="one.pdf"),
            _chunk("two", source="two.pdf"),
        ]
    )

    hits = search("question", 5, doc="two.pdf")

    assert [hit.chunk.id for hit in hits] == ["two"]


def test_search_applies_course_and_document_filters_together(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    index_chunks(
        [
            _chunk("match", course="Python", source="target.pdf"),
            _chunk("wrong-course", course="Mathématiques", source="target.pdf"),
            _chunk("wrong-doc", course="Python", source="other.pdf"),
        ]
    )

    hits = search("question", 5, course="Python", doc="target.pdf")

    assert [hit.chunk.id for hit in hits] == ["match"]


@pytest.mark.parametrize("hybrid_enabled", [False, True])
def test_exam_chunks_use_separate_collection_and_explicit_search_filter(
    collection, monkeypatch, hybrid_enabled
):
    monkeypatch.setattr(
        vectorstore.settings, "hybrid_search_enabled", hybrid_enabled
    )
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    course_chunk = _chunk("course", content="Lecture notes on algorithms.")
    exam_chunk = _chunk(
        "exam",
        source="exam.pdf",
        content="QuasarXylophone is the exam keyword.",
    ).model_copy(update={"document_type": "exam"})

    assert index_chunks([course_chunk, exam_chunk]) == 2
    course_hits = search("QuasarXylophone", 5)
    exam_hits = search("QuasarXylophone", 5, document_type="exam")

    assert collection.count() == 1
    assert vectorstore._get_collection("exam").count() == 1
    assert [hit.chunk.id for hit in course_hits] == ["course"]
    assert [hit.chunk.id for hit in exam_hits] == ["exam"]


def test_reimporting_document_as_exam_removes_previous_course_chunks(
    collection, monkeypatch
):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    course_chunk = _chunk(
        "old-course",
        source="same.pdf",
        content="Secret exam content QuasarXylophone.",
    )
    exam_chunk = _chunk(
        "new-exam",
        source="same.pdf",
        content="Secret exam content QuasarXylophone.",
    ).model_copy(update={"document_type": "exam"})
    index_chunks([course_chunk])
    assert collection.count() == 1

    index_chunks([exam_chunk])

    assert collection.count() == 0
    assert vectorstore._get_collection("exam").count() == 1
    assert search("QuasarXylophone", 5) == []
    assert [hit.chunk.id for hit in search(
        "QuasarXylophone", 5, document_type="exam"
    )] == ["new-exam"]


def test_quiz_generation_uses_course_chunks_and_excludes_exam_chunks(
    collection, monkeypatch
):
    from app.config import settings
    from app.llm import GenerationResult
    from core import quiz

    monkeypatch.setattr(settings, "quiz_llm_verification", False)
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    course_chunk = _chunk(
        "course",
        content=(
            "Gradient descent updates weights iteratively using the gradient. "
            "Each step moves parameters in the direction that reduces the loss."
        ),
    )
    exam_chunk = _chunk(
        "exam",
        source="exam.pdf",
        content="EXAM-ONLY-CONFIDENTIAL: QuasarXylophone.",
    ).model_copy(update={"document_type": "exam"})
    index_chunks([course_chunk, exam_chunk])
    prompts = []

    class FakeLLM:
        def generate_with_metadata(self, prompt, **_kwargs):
            prompts.append(prompt)
            return GenerationResult(
                content=(
                    '{"type":"short","question":"What does gradient descent update?",'
                    '"choices":null,"correct_answer":"weights",'
                    '"explanation":"Gradient descent updates weights.",'
                    '"notion":"gradient descent"}'
                ),
                done_reason="stop",
            )

    monkeypatch.setattr(quiz, "LLMClient", FakeLLM)

    generated = quiz.generate_quiz("Python", n=1, types="short", lang="en")

    assert len(generated.questions) == 1
    assert generated.questions[0].source.doc == "course.pdf"
    assert "EXAM-ONLY-CONFIDENTIAL" not in "\n".join(prompts)


def test_answer_grading_never_uses_exam_only_chunks(collection, monkeypatch):
    from core import grading

    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    exam_chunk = _chunk(
        "exam",
        source="exam.pdf",
        content="EXAM-ONLY-CONFIDENTIAL: QuasarXylophone.",
    ).model_copy(update={"document_type": "exam"})
    index_chunks([exam_chunk])

    grade = grading.grade_answer(
        "What is QuasarXylophone?",
        "It is an exam concept.",
        course="Python",
    )

    assert grade.status == "no_reference"
    assert grade.sources == []
    assert "EXAM-ONLY-CONFIDENTIAL" not in grade.feedback


def test_search_converts_cosine_distance_to_similarity(collection, monkeypatch):
    monkeypatch.setattr(vectorstore, "embed_texts", lambda _texts: [[0.8, 0.6]])
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    index_chunks([_chunk("angled")])

    hits = search("angled query", 1)

    assert hits[0].score == pytest.approx(0.8)


def test_search_clamps_score_for_opposite_vectors(collection, monkeypatch):
    monkeypatch.setattr(vectorstore, "embed_texts", lambda _texts: [[-1.0, 0.0]])
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    index_chunks([_chunk("opposite")])

    hits = search("opposite query", 1)

    assert hits[0].score == 0.0


def test_search_rejects_non_positive_result_count(collection):
    with pytest.raises(ValueError, match="at least 1"):
        search("question", 0)


def test_tokenizer_normalizes_french_and_english_accents():
    assert tokenize("RÉseaux, naïve algorithms!") == [
        "reseaux",
        "naive",
        "algorithms",
    ]


def test_rrf_is_deterministic_and_uses_k_60():
    rankings = [["vector-first", "shared"], ["shared", "bm25-first"]]

    fused = reciprocal_rank_fusion(rankings)

    assert fused == reciprocal_rank_fusion(rankings)
    assert [item for item, _ in fused] == ["shared", "vector-first", "bm25-first"]
    assert fused[0][1] == pytest.approx((1 / 62) + (1 / 61))


def test_bm25_finds_rare_exact_term_when_vector_top_misses_it(
    collection, monkeypatch
):
    monkeypatch.setattr(vectorstore.settings, "hybrid_search_enabled", True)
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [
            [0.8, 0.6] if "quasarxylophone" in text.casefold() else [1.0, 0.0]
            for text in texts
        ],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    target = _chunk(
        "rare-target",
        content="QuasarXylophone is the rare exact course term.",
    )
    decoy = _chunk("vector-decoy", content="An unrelated Python overview.")
    index_chunks([target, decoy])

    def vector_query(*, query_embeddings, n_results, where, include):
        stored = collection.get(
            ids=["vector-decoy"],
            include=["documents", "metadatas"],
        )
        return {
            "ids": [stored["ids"]],
            "documents": [stored["documents"]],
            "metadatas": [stored["metadatas"]],
            "distances": [[0.1]],
        }

    monkeypatch.setattr(collection, "query", vector_query)

    hits = search("QuasarXylophone", 2, course="Python")

    assert [hit.chunk.id for hit in hits] == ["vector-decoy", "rare-target"]
    rare_hit = next(hit for hit in hits if hit.chunk.id == "rare-target")
    assert rare_hit.score == pytest.approx(0.8)
    assert rare_hit.vector_max_score == pytest.approx(0.9)


def test_bm25_index_rebuilds_imported_chunks_after_restart(collection, monkeypatch):
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    index_chunks(
        [
            _chunk(
                "imported",
                content="The imported document contains quasarxylophone.",
            )
        ]
    )
    assert vectorstore._bm25_index is None

    rebuilt = vectorstore._get_bm25_index()

    assert rebuilt.rank("quasarxylophone", 5) == ["imported"]


def test_hybrid_search_preserves_course_filter(collection, monkeypatch):
    monkeypatch.setattr(vectorstore.settings, "hybrid_search_enabled", True)
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    index_chunks(
        [
            _chunk(
                "python",
                course="Python",
                content="QuasarXylophone is used in this course.",
            ),
            _chunk(
                "math",
                course="Mathématiques",
                content="QuasarXylophone is used in this course.",
            ),
        ]
    )

    hits = search("QuasarXylophone", 5, course="Python")

    assert [hit.chunk.id for hit in hits] == ["python"]
    assert {hit.chunk.course_name for hit in hits} == {"Python"}


def test_first_bm25_build_for_1000_chunks_takes_under_two_seconds(monkeypatch):
    chunks = [
        _chunk(
            f"chunk-{index:04d}",
            content=f"Factitious document chunk {index} about retrieval.",
        )
        for index in range(1000)
    ]
    monkeypatch.setattr(
        vectorstore,
        "list_course_chunks",
        lambda course, document_type="course": (
            chunks if course is None and document_type == "course" else []
        ),
    )
    monkeypatch.setattr(vectorstore, "_bm25_index", None)
    started = time.perf_counter()

    index = vectorstore._get_bm25_index()

    elapsed = time.perf_counter() - started
    assert len(index.chunks) == 1000
    assert elapsed < 2.0


def test_rrf_disabled_keeps_vector_only_behavior(collection, monkeypatch):
    monkeypatch.setattr(vectorstore.settings, "hybrid_search_enabled", False)
    monkeypatch.setattr(
        vectorstore,
        "_get_bm25_index",
        lambda: pytest.fail("BM25 index must not be used when hybrid search is disabled."),
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    index_chunks([_chunk("vector-only")])

    hits = search("boucles", 1)

    assert [hit.chunk.id for hit in hits] == ["vector-only"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].vector_max_score is None


def test_deleting_document_invalidates_bm25_cache(collection, monkeypatch):
    monkeypatch.setattr(vectorstore.settings, "hybrid_search_enabled", True)
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    target = _chunk(
        "rare-target",
        source="rare.pdf",
        content="Rare term quasarxylophone appears here.",
    )
    index_chunks([target, _chunk("other", source="other.pdf")])
    assert any(hit.chunk.id == "rare-target" for hit in search("quasarxylophone", 5))

    delete_document("rare.pdf")

    assert all(
        hit.chunk.id != "rare-target"
        for hit in search("quasarxylophone", 5)
    )


def test_deleting_exam_document_invalidates_exam_bm25_index(collection, monkeypatch):
    monkeypatch.setattr(vectorstore.settings, "hybrid_search_enabled", True)
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda _query: [1.0, 0.0])
    exam_chunk = _chunk(
        "exam-target",
        source="exam.pdf",
        content="QuasarXylophone appears only in this exam.",
    ).model_copy(update={"document_type": "exam"})
    index_chunks([exam_chunk])
    assert any(
        hit.chunk.id == "exam-target"
        for hit in search("quasarxylophone", 5, document_type="exam")
    )
    assert vectorstore._exam_bm25_index is not None

    delete_document("exam.pdf")

    assert vectorstore._exam_bm25_index is None
    assert search("quasarxylophone", 5, document_type="exam") == []
