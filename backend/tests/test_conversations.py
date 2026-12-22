from uuid import uuid4

import pytest

from core import db
from api import main
from api.auth import core as auth
from app.config import settings
from fastapi.testclient import TestClient
from tests.test_auth import ORIGIN, PASSWORD, _client


def test_conversation_lifecycle_and_sources(tmp_path):
    path = tmp_path / "conversations.db"
    owner = str(uuid4())
    with db._connection(path) as connection:
        connection.execute("INSERT INTO users (id,email,password_hash,created_at) VALUES (?,?,?,?)", (owner, owner + "@test", "hash", "now"))
    conversation = db.create_conversation(owner, db_path=path)
    assert db.list_conversations(owner, db_path=path)[0]["id"] == conversation["id"]
    sources = [{"doc": "flutter.pdf", "course": "Flutter", "page": 4, "excerpt": "Un extrait."}]
    db.add_conversation_message(conversation["id"], owner, "Comment fonctionne setState ?", "Réponse", sources, "Flutter", db_path=path)
    reopened = db.get_conversation(conversation["id"], owner, db_path=path)
    assert reopened["title"] == "Comment fonctionne setState ?"
    assert reopened["course"] == "Flutter"
    assert reopened["messages"][0]["sources"] == sources
    assert reopened["messages"][0]["course"] == "Flutter"
    assert db.delete_conversation(conversation["id"], owner, db_path=path) is True
    assert db.get_conversation(conversation["id"], owner, db_path=path) is None


def test_conversation_isolation_and_missing_conversation(tmp_path):
    path = tmp_path / "conversations.db"
    owner, other = str(uuid4()), str(uuid4())
    with db._connection(path) as connection:
        connection.executemany("INSERT INTO users (id,email,password_hash,created_at) VALUES (?,?,?,?)", [(owner, owner + "@test", "hash", "now"), (other, other + "@test", "hash", "now")])
    conversation = db.create_conversation(owner, db_path=path)
    assert db.get_conversation(conversation["id"], other, db_path=path) is None
    assert db.delete_conversation(conversation["id"], other, db_path=path) is False
    with pytest.raises(ValueError, match="Conversation not found"):
        db.add_conversation_message(conversation["id"], other, "Q", "A", [], None, db_path=path)
    assert db.get_conversation(str(uuid4()), owner, db_path=path) is None


def test_conversation_endpoints_enforce_owner(monkeypatch, tmp_path):
    first = _client(monkeypatch, tmp_path)
    created = first.post("/conversations").json()["conversation"]["id"]
    missing = first.get("/conversations/does-not-exist")
    assert missing.status_code == 404
    second = TestClient(main.app, base_url="https://testserver", headers={"Origin": ORIGIN})
    second.get("/auth/csrf")
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    response = second.post("/auth/register", json={"email": f"other-{uuid4()}@example.com", "password": PASSWORD})
    assert response.status_code == 201
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    assert second.get(f"/conversations/{created}").status_code == 404
    assert second.delete(f"/conversations/{created}").status_code == 404
