"""Optional local integration test requiring Ollama with BGE-M3 installed."""

import httpx
import pytest
import chromadb

from app.schemas import DocumentChunk
from core import vectorstore
from core.embeddings import embed_query
from core.vectorstore import index_chunks, search


def _ollama_has_bge_m3():
    try:
        response = httpx.get(
            "http://localhost:11434/api/tags",
            timeout=2.0,
        )
        response.raise_for_status()
    except httpx.HTTPError:
        return False
    models = response.json().get("models", [])
    return any(model.get("name", "").split(":")[0] == "bge-m3" for model in models)


@pytest.mark.skipif(
    not _ollama_has_bge_m3(),
    reason="Local Ollama with the bge-m3 model is not available.",
)
def test_local_ollama_embedding_and_chroma_search(monkeypatch, tmp_path):
    vector = embed_query("Une boucle for parcourt une séquence.")
    assert vector

    client = chromadb.PersistentClient(path=str(tmp_path / "integration-chroma"))
    collection = client.get_or_create_collection(
        name="courses",
        metadata={"hnsw:space": "cosine"},
    )
    monkeypatch.setattr(vectorstore, "_client", client)
    monkeypatch.setattr(vectorstore, "_collection", collection)
    chunk = DocumentChunk(
        id="integration-chunk",
        document_id="integration-document",
        content="Une boucle for parcourt les éléments d'une séquence.",
        page_number=1,
        course_name="Python",
        chapter=None,
        document_type="course",
        source="integration.pdf",
    )

    assert index_chunks([chunk]) == 1
    hits = search("Comment parcourir une séquence ?", 1)

    assert hits
    assert hits[0].chunk.id == chunk.id
