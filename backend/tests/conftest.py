from pathlib import Path

import pytest

from app.config import settings
from core import vectorstore


@pytest.fixture(autouse=True)
def isolate_storage(monkeypatch, tmp_path):
    project_data = (Path(__file__).resolve().parents[1] / "data").resolve()
    db_path = (tmp_path / "app.db").resolve()
    eval_path = (tmp_path / "eval.db").resolve()
    chroma_path = (tmp_path / "chroma").resolve()
    for path in (db_path, eval_path, chroma_path):
        if path == project_data or project_data in path.parents:
            pytest.fail(f"test storage points into forbidden backend/data: {path}")
    monkeypatch.setattr(settings, "database_path", db_path)
    monkeypatch.setattr(settings, "eval_database_path", eval_path)
    monkeypatch.setattr(vectorstore, "CHROMA_PATH", chroma_path)
    monkeypatch.setattr(vectorstore, "_collection", None)
    monkeypatch.setattr(vectorstore, "_exam_collection", None)
    monkeypatch.setattr(vectorstore, "_client", None)
    monkeypatch.setattr(vectorstore, "_bm25_index", None)
    monkeypatch.setattr(vectorstore, "_exam_bm25_index", None)
    try:
        yield
    finally:
        vectorstore.close_client()
