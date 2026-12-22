from types import SimpleNamespace

from api import main
from core import vectorstore


def test_course_is_derived_from_pdf_filename():
    import re
    assert main._course_from_filename("Cours Machine Learning (2026).pdf") == "cours_machine_learning_2026"
    assert main._course_from_filename("Cours Flutter — Gestion_d'état (version pédagogique).pdf") == "cours_flutter_gestion_d_etat_version_pedagogique"
    assert main._course_from_filename("cours_python-avance.pdf") == "cours_python_avance"
    assert main._course_from_filename("éàûïç !? ().PDF") == "eauic"
    assert len(main._course_from_filename(("a" * 79) + " " + ("b" * 20) + ".pdf")) <= 80
    assert not main._course_from_filename(("a" * 79) + " " + ("b" * 20) + ".pdf").endswith("_")
    assert re.fullmatch(r"document_\d{14}", main._course_from_filename(".pdf"))
    assert re.fullmatch(r"document_\d{14}", main._course_from_filename("   ().pdf"))
    assert re.fullmatch(r"document_\d{14}", main._course_from_filename(""))


def test_update_document_course_updates_every_chroma_chunk(monkeypatch):
    class Collection:
        def __init__(self):
            self.updated = None
        def get(self, **kwargs):
            return {"ids": ["a", "b"], "metadatas": [{"source": "a.pdf", "course_name": "A"}, {"source": "a.pdf", "course_name": "A"}]}
        def update(self, **kwargs):
            self.updated = kwargs
    collection = Collection()
    empty_collection = Collection()
    empty_collection.get = lambda **kwargs: {"ids": [], "metadatas": []}
    monkeypatch.setattr(
        vectorstore,
        "_get_collection",
        lambda document_type="course": (
            collection if document_type == "course" else empty_collection
        ),
    )
    assert vectorstore.update_document_course("a.pdf", "B") == 2
    assert collection.updated["ids"] == ["a", "b"]
    assert [item["course_name"] for item in collection.updated["metadatas"]] == ["B", "B"]


def test_course_filter_is_forwarded_to_chroma(monkeypatch):
    captured = {}
    class Collection:
        def query(self, **kwargs):
            captured.update(kwargs)
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    monkeypatch.setattr(
        vectorstore,
        "_get_collection",
        lambda document_type="course": Collection(),
    )
    monkeypatch.setattr(vectorstore, "embed_query", lambda query: [0.0])
    monkeypatch.setattr(vectorstore.settings, "hybrid_search_enabled", False)
    vectorstore.search("question", 3, course="Cours A")
    assert captured["where"] == {"course_name": "Cours A"}
