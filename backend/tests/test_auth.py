from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from threading import Event
from pathlib import Path
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient

from api import main
from api.auth import core as auth
from app.config import settings
from core import db

main.settings.auth_env = "dev"
ORIGIN = "http://localhost:5173"
PASSWORD = "Correct-Horse-972!"


def _client(monkeypatch, tmp_path: Path) -> TestClient:
    auth._attempts.clear()
    auth._failed_logins.clear()
    monkeypatch.setattr(settings, "database_path", tmp_path / f"{uuid4()}.db")
    monkeypatch.setattr(settings, "auth_env", "dev")
    monkeypatch.setattr(settings, "jwt_secret", "")
    client = TestClient(main.app, base_url="https://testserver", headers={"Origin": ORIGIN})
    client.get("/auth/csrf")
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    response = client.post("/auth/register", json={"email": f"user-{uuid4()}@example.com", "password": PASSWORD, "display_name": "User"})
    assert response.status_code == 201
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    return client


def test_register_sets_cookie_flags_and_never_returns_tokens(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    response = client.post("/auth/login", json={"email": client.get("/auth/me").json()["user"]["email"], "password": PASSWORD})
    assert response.status_code == 200
    assert set(response.json()) == {"user"}
    assert not any(key in response.text.lower() for key in ("access_token", "refresh_token", "password_hash"))
    cookies = response.headers.get_list("set-cookie")
    access = next(value for value in cookies if value.startswith("access_token="))
    refresh = next(value for value in cookies if value.startswith("refresh_token="))
    csrf = next(value for value in cookies if value.startswith("csrf_token="))
    assert "httponly" in access.lower() and "path=/;" in access.lower() and "samesite=lax" in access.lower()
    assert "httponly" in refresh.lower() and "path=/auth" in refresh.lower()
    assert "httponly" not in csrf.lower() and "path=/;" in csrf.lower()
    with db._connection() as connection:
        stored = connection.execute("SELECT token_hash FROM sessions").fetchall()
    assert stored and all(len(row["token_hash"]) == 64 for row in stored)


def test_secure_cookie_flag_follows_configuration(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "cookie_secure", True)
    client = TestClient(main.app, base_url="https://testserver", headers={"Origin": ORIGIN})
    monkeypatch.setattr(settings, "database_path", tmp_path / "secure.db")
    monkeypatch.setattr(settings, "auth_env", "dev")
    client.get("/auth/csrf")
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    response = client.post("/auth/register", json={"email": f"secure-{uuid4()}@example.com", "password": PASSWORD})
    assert response.status_code == 201
    assert all("secure" in value.lower() for value in response.headers.get_list("set-cookie"))


def test_duplicate_email_and_password_rules_are_rejected(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    user = client.get("/auth/me").json()["user"]
    duplicate = client.post("/auth/register", json={"email": user["email"].upper(), "password": PASSWORD})
    weak = client.post("/auth/register", json={"email": f"weak-{uuid4()}@example.com", "password": "password123"})
    short = client.post("/auth/register", json={"email": f"short-{uuid4()}@example.com", "password": "short"})
    long = client.post("/auth/register", json={"email": f"long-{uuid4()}@example.com", "password": "x" * 129})
    assert [duplicate.status_code, weak.status_code, short.status_code, long.status_code] == [422, 422, 422, 422]
    assert duplicate.json()["message"] == "Unable to create account with these details."


def test_login_errors_match_and_lockout_after_five_failures(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    email = client.get("/auth/me").json()["user"]["email"]
    dummy_checks = []
    original_verify = auth.verify_password
    def spy_verify(encoded, password):
        dummy_checks.append(encoded == auth._DUMMY_HASH)
        return original_verify(encoded, password)
    monkeypatch.setattr(auth, "verify_password", spy_verify)
    wrong = client.post("/auth/login", json={"email": email, "password": "wrong-password"})
    unknown = client.post("/auth/login", json={"email": f"unknown-{uuid4()}@example.com", "password": "wrong-password"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["message"] == unknown.json()["message"] == "Identifiants invalides"
    assert True in dummy_checks
    client.post("/auth/login", json={"email": email, "password": "wrong-password"})
    client.post("/auth/login", json={"email": email, "password": "wrong-password"})
    client.post("/auth/login", json={"email": email, "password": "wrong-password"})
    fifth = client.post("/auth/login", json={"email": email, "password": "wrong-password"})
    assert fifth.status_code == 429
    assert fifth.headers["Retry-After"] == "900"


def test_known_and_unknown_login_failures_use_equivalent_operations(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    known_email = client.get("/auth/me").json()["user"]["email"]
    unknown_email = f"unknown-{uuid4()}@example.com"
    original_connection = db._connection
    original_verify = auth.verify_password
    original_log = main._auth_log
    active_case = {"name": None}
    sql_verbs = {"known": [], "unknown": []}
    hash_parameters = {"known": [], "unknown": []}
    log_calls = {"known": [], "unknown": []}

    @contextmanager
    def trace_connection(*args, **kwargs):
        with original_connection(*args, **kwargs) as connection:
            case = active_case["name"]
            if case is not None:
                connection.set_trace_callback(
                    lambda sql: sql_verbs[case].append(sql.lstrip().split(None, 1)[0].upper())
                )
            yield connection

    def spy_verify(encoded, password):
        case = active_case["name"]
        if case is not None:
            hash_parameters[case].append("$".join(encoded.split("$")[:4]))
        return original_verify(encoded, password)

    def spy_log(event, *, user_id=None, outcome="ok"):
        case = active_case["name"]
        if case is not None:
            log_calls[case].append((event, user_id is not None, outcome))
        return original_log(event, user_id=user_id, outcome=outcome)

    monkeypatch.setattr(db, "_connection", trace_connection)
    monkeypatch.setattr(auth, "verify_password", spy_verify)
    monkeypatch.setattr(main, "_auth_log", spy_log)

    responses = {}
    for case, email in (("known", known_email), ("unknown", unknown_email)):
        auth._attempts.clear()
        auth._failed_logins.clear()
        if case == "known":
            with original_connection() as connection:
                connection.execute("UPDATE users SET failed_logins=0,locked_until=NULL WHERE email=?", (known_email,))
        active_case["name"] = case
        responses[case] = client.post(
            "/auth/login",
            json={"email": email, "password": "Wrong-Operation-Password-731!"},
        )
        active_case["name"] = None

    assert responses["known"].status_code == responses["unknown"].status_code == 401
    assert responses["known"].json() == responses["unknown"].json()
    for case in ("known", "unknown"):
        assert sql_verbs[case].count("SELECT") == 1
        assert sql_verbs[case].count("UPDATE") == 1
        assert sql_verbs[case].count("INSERT") == 1
        assert hash_parameters[case] and len(hash_parameters[case]) == 1
        assert log_calls[case] == [("login", case == "known", "fail")]
    assert hash_parameters["known"] == hash_parameters["unknown"]
    with original_connection() as connection:
        assert connection.execute("SELECT failed_logins FROM users WHERE email=?", (known_email,)).fetchone()[0] == 1
        assert connection.execute("SELECT touches FROM auth_login_padding WHERE id=1").fetchone()[0] == 1


def test_refresh_rotates_and_reuse_revokes_session_family(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    old = client.cookies.get(auth.REFRESH_COOKIE)
    refreshed = client.post("/auth/refresh")
    assert refreshed.status_code == 200
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    new = client.cookies.get(auth.REFRESH_COOKIE)
    assert old != new
    client.cookies.delete(auth.REFRESH_COOKIE, path="/auth")
    client.cookies.set(auth.REFRESH_COOKIE, old, path="/auth")
    reused = client.post("/auth/refresh")
    assert reused.status_code == 401
    with db._connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM sessions WHERE revoked_at IS NULL").fetchone()[0] == 0


def test_logout_revokes_refresh_and_csrf_origin_are_enforced(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    refresh = client.cookies.get(auth.REFRESH_COOKIE)
    no_csrf = client.post("/auth/logout", headers={"X-CSRF-Token": "wrong"})
    assert no_csrf.status_code == 403
    bad_origin = client.post("/auth/logout", headers={"Origin": "https://evil.example", "X-CSRF-Token": client.cookies[auth.CSRF_COOKIE]})
    assert bad_origin.status_code == 403
    logged_out = client.post("/auth/logout")
    assert logged_out.status_code == 200
    client.get("/auth/csrf")
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    client.cookies.delete(auth.REFRESH_COOKIE, path="/auth")
    client.cookies.set(auth.REFRESH_COOKIE, refresh, path="/auth")
    assert client.post("/auth/refresh").status_code == 401


def test_tampered_wrong_type_expired_and_none_tokens_fail(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    with pytest.raises(Exception):
        auth.decode_access_token("tampered")
    none = jwt.encode({"sub": "x", "jti": "x", "iat": 1, "exp": 9999999999, "type": "access"}, key="", algorithm="none")
    with pytest.raises(Exception):
        auth.decode_access_token(none)
    refresh_type = auth.create_access_token("user", token_type="refresh")
    expired = jwt.encode({"sub": "x", "jti": "x", "iat": 1, "exp": 2, "type": "access"}, auth.secret(), algorithm="HS256")
    with pytest.raises(Exception):
        auth.decode_access_token(refresh_type)
    with pytest.raises(Exception):
        auth.decode_access_token(expired)
    client.cookies.delete(auth.ACCESS_COOKIE, path="/")
    client.cookies.set(auth.ACCESS_COOKIE, expired, path="/")
    assert client.get("/courses").status_code == 401


def test_missing_csrf_and_disallowed_origin_fail_state_changes(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    no_header = client.post("/auth/logout", headers={"X-CSRF-Token": ""})
    bad_origin = client.post("/auth/logout", headers={"Origin": "https://attacker.example", "X-CSRF-Token": client.cookies[auth.CSRF_COOKIE]})
    assert no_header.status_code == 403
    assert bad_origin.status_code == 403


def test_protected_endpoints_require_authentication(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "database_path", tmp_path / "unauth.db")
    monkeypatch.setattr(settings, "auth_env", "dev")
    client = TestClient(main.app)
    for path in ("/status", "/courses", "/documents", "/history", "/stats", "/jobs/missing", "/auth/me"):
        assert client.get(path).status_code == 401


def test_logout_all_invalidates_all_access_sessions(monkeypatch, tmp_path):
    first = _client(monkeypatch, tmp_path)
    user = first.get("/auth/me").json()["user"]
    second = TestClient(main.app, headers={"Origin": ORIGIN})
    second.get("/auth/csrf")
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    second.post("/auth/login", json={"email": user["email"], "password": PASSWORD})
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    assert second.post("/auth/logout-all").status_code == 200
    assert first.get("/auth/me").status_code == 401
    assert second.get("/auth/me").status_code == 401


def test_change_password_revokes_other_sessions_only(monkeypatch, tmp_path):
    first = _client(monkeypatch, tmp_path)
    user = first.get("/auth/me").json()["user"]
    second = TestClient(main.app, headers={"Origin": ORIGIN})
    second.get("/auth/csrf")
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    second.post("/auth/login", json={"email": user["email"], "password": PASSWORD})
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    response = second.post("/auth/change-password", json={"current_password": PASSWORD, "new_password": "New-Correct-Password-741!"})
    assert response.status_code == 200
    assert second.get("/auth/me").status_code == 200
    assert first.get("/auth/me").status_code == 401
    relogin = TestClient(main.app, headers={"Origin": ORIGIN})
    relogin.get("/auth/csrf")
    relogin.headers["X-CSRF-Token"] = relogin.cookies[auth.CSRF_COOKIE]
    assert relogin.post("/auth/login", json={"email": user["email"], "password": "New-Correct-Password-741!"}).status_code == 200


def test_app_requires_strong_jwt_secret_outside_dev(monkeypatch):
    monkeypatch.setattr(settings, "auth_env", "production")
    monkeypatch.setattr(settings, "jwt_secret", "too-short")
    with pytest.raises(RuntimeError):
        with TestClient(main.app) as client:
            client.get("/health")


def test_dev_jwt_secret_is_random_for_this_process(monkeypatch):
    monkeypatch.setattr(settings, "auth_env", "dev")
    monkeypatch.setattr(settings, "jwt_secret", "")
    assert auth.secret() == auth._DEV_SECRET
    assert len(auth.secret()) >= 64


def test_auth_stderr_never_contains_credentials_or_hashes(monkeypatch, tmp_path, capsys):
    client = _client(monkeypatch, tmp_path)
    user = client.get("/auth/me").json()["user"]
    capsys.readouterr()
    password = PASSWORD
    prior_refresh = client.cookies[auth.REFRESH_COOKIE]
    prior_access = client.cookies[auth.ACCESS_COOKIE]

    login = client.post("/auth/login", json={"email": user["email"], "password": password})
    assert login.status_code == 200
    new_refresh = client.cookies[auth.REFRESH_COOKIE]
    new_access = client.cookies[auth.ACCESS_COOKIE]
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    wrong = client.post("/auth/login", json={"email": user["email"], "password": "Wrong-Password-998!"})
    assert wrong.status_code == 401
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    refreshed = client.post("/auth/refresh")
    assert refreshed.status_code == 200
    rotated_refresh = client.cookies[auth.REFRESH_COOKIE]
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    client.cookies.delete(auth.REFRESH_COOKIE, path="/auth")
    client.cookies.set(auth.REFRESH_COOKIE, new_refresh, path="/auth")
    reused = client.post("/auth/refresh")
    assert reused.status_code == 401

    with db._connection() as connection:
        row = connection.execute("SELECT password_hash FROM users WHERE id=?", (user["id"],)).fetchone()
        hashes = [row["password_hash"]]
        hashes.extend(
            record["token_hash"]
            for record in connection.execute("SELECT token_hash FROM sessions WHERE user_id=?", (user["id"],)).fetchall()
        )
    stderr = capsys.readouterr().err
    assert "auth_event event=login outcome=ok" in stderr
    assert "auth_event event=login outcome=fail" in stderr
    assert "auth_event event=refresh outcome=ok" in stderr
    assert "auth_event event=refresh_reuse outcome=detected" in stderr
    for secret_value in (password, "Wrong-Password-998!", prior_refresh, prior_access, new_refresh, new_access, rotated_refresh, *hashes):
        assert secret_value not in stderr
    assert "$argon2" not in stderr


def test_only_one_active_job_per_user(monkeypatch):
    release = Event()
    user_id = str(uuid4())
    job_id = main._submit_job(lambda _job_id: release.wait(2), {}, user_id=user_id)
    try:
        with pytest.raises(main.APIError) as error:
            main._submit_job(lambda _job_id: None, {}, user_id=user_id)
        assert error.value.status_code == 409
    finally:
        release.set()
    # Let the single background worker finish before another test uses the queue.
    import time
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and main._JOBS[job_id]["state"] in {"queued", "running"}:
        time.sleep(0.01)
    assert main._JOBS[job_id]["state"] == "done"


def test_v4_to_current_schema_migration_preserves_rows_and_leaves_legacy_unowned(tmp_path):
    path = tmp_path / "v4.db"
    with sqlite3.connect(path) as connection:
        connection.executescript("""
        CREATE TABLE schema_version(version INTEGER NOT NULL);
        INSERT INTO schema_version VALUES (4);
        CREATE TABLE quizzes(id TEXT PRIMARY KEY, ts TEXT NOT NULL, course TEXT, doc TEXT, lang TEXT NOT NULL, seed INTEGER, model TEXT NOT NULL, n_requested INTEGER NOT NULL, n_produced INTEGER NOT NULL, stats_json TEXT NOT NULL);
        INSERT INTO quizzes VALUES ('quiz-v4','ts','Python',NULL,'fr',NULL,'test',1,1,'{}');
        CREATE TABLE quiz_results(id TEXT PRIMARY KEY, ts TEXT NOT NULL, quiz_id TEXT, question_id TEXT, course TEXT, doc TEXT, question TEXT NOT NULL, user_answer TEXT NOT NULL, correct_answer TEXT NOT NULL, score REAL, max_score REAL NOT NULL, source_doc TEXT, source_page INTEGER, passage_text TEXT NOT NULL, grading_json TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'real');
        INSERT INTO quiz_results VALUES ('result-v4','ts',NULL,NULL,'Python',NULL,'Q','A','A',8,10,NULL,NULL,'P','{}','real');
        CREATE TABLE answer_history(id TEXT PRIMARY KEY, ts TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, found INTEGER NOT NULL, citations_json TEXT NOT NULL, latency_ms REAL NOT NULL);
        INSERT INTO answer_history VALUES ('answer-v4','ts','Q','A',1,'[]',12.5);
        CREATE TABLE documents(doc TEXT PRIMARY KEY, course TEXT NOT NULL, uploaded_at TEXT, size_bytes INTEGER);
        INSERT INTO documents VALUES ('legacy.pdf','Python','ts',25);
        """)
    with db._connection(path) as connection:
        assert connection.execute("SELECT version FROM schema_version").fetchone()[0] == db.SCHEMA_VERSION
        assert tuple(connection.execute("SELECT id,user_id FROM quizzes").fetchone()) == ("quiz-v4", None)
        assert tuple(connection.execute("SELECT id,user_id FROM quiz_results").fetchone()) == ("result-v4", None)
        assert tuple(connection.execute("SELECT id,user_id FROM answer_history").fetchone()) == ("answer-v4", None)
        document = connection.execute(
            "SELECT doc, uploaded_by, document_type FROM documents"
        ).fetchone()
        assert tuple(document) == ("legacy.pdf", None, "course")
        result_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(quiz_results)")
        }
        question_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(quiz_questions)")
        }
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        document_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(documents)")
        }
        assert "document_type" in document_columns
        assert "notion" in result_columns
        assert "notion" in question_columns
        assert "mastery" in tables
        assert connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='conversations'").fetchone() is not None
    with db._connection(path) as connection:
        assert connection.execute("SELECT version FROM schema_version").fetchone()[0] == db.SCHEMA_VERSION


def test_user_resources_history_stats_and_document_delete_are_isolated(monkeypatch, tmp_path):
    first = _client(monkeypatch, tmp_path)
    owner = first.get("/auth/me").json()["user"]
    second = TestClient(main.app, headers={"Origin": ORIGIN})
    second.get("/auth/csrf")
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    registered = second.post("/auth/register", json={"email": f"other-{uuid4()}@example.com", "password": PASSWORD})
    assert registered.status_code == 201
    second.headers["X-CSRF-Token"] = second.cookies[auth.CSRF_COOKIE]
    other = second.get("/auth/me").json()["user"]
    quiz_id, question_id, job_id = str(uuid4()), str(uuid4()), str(uuid4())
    with db._connection() as connection:
        connection.execute("INSERT INTO quizzes(id,ts,lang,model,n_requested,n_produced,stats_json,user_id) VALUES(?, 'ts','fr','test',1,1,'{}',?)", (quiz_id, owner["id"]))
        connection.execute("INSERT INTO quiz_questions(id,quiz_id,position,type,question,correct_answer,explanation,source_doc,source_page,chunk_id,passage_text) VALUES(?,?,1,'short','Q','A','why','shared.pdf',1,'chunk','source')", (question_id, quiz_id))
        connection.execute("INSERT INTO documents(doc,course,uploaded_at,size_bytes,uploaded_by) VALUES('shared.pdf','Python','ts',1,?)", (owner["id"],))
        connection.execute("INSERT INTO answer_history(id,ts,question,answer,found,citations_json,latency_ms) VALUES('legacy-history','ts','legacy','hidden',1,'[]',1)")
        connection.execute("INSERT INTO quiz_results(id,ts,course,question,user_answer,correct_answer,score,max_score,passage_text,grading_json,source) VALUES('legacy-grade','ts','Python','Q','A','A',8,10,'P','{}','real')")
    db.log_answer(question="A question", answer="A", found=True, citations=[], latency_ms=1, user_id=owner["id"])
    db.log_answer(question="B question", answer="B", found=True, citations=[], latency_ms=1, user_id=other["id"])
    db.log_quiz_result(quiz_id=quiz_id, question_id=question_id, course="Python", doc="shared.pdf", question="Q", user_answer="A", correct_answer="A", score=10, max_score=10, source_doc="shared.pdf", source_page=1, passage_text="source", grading={}, user_id=owner["id"])
    db.log_quiz_result(quiz_id=None, question_id=None, course="Python", doc="B.pdf", question="B Q", user_answer="B", correct_answer="B", score=6, max_score=10, source_doc="B.pdf", source_page=2, passage_text="B source", grading={}, user_id=other["id"])
    main._JOBS[job_id] = {"job_id": job_id, "state": "done", "progress": {}, "result": {}, "user_id": owner["id"]}
    grade_b = second.post("/grade", json={"question_id": question_id, "student_answer": "anything"})
    summary_a = first.get(f"/quizzes/{quiz_id}/summary")
    summary_b = second.get(f"/quizzes/{quiz_id}/summary")
    job_a = first.get(f"/jobs/{job_id}")
    job_b = second.get(f"/jobs/{job_id}")
    history_a = first.get("/history").json()["items"]
    history_b = second.get("/history").json()["items"]
    stats_a = first.get("/stats").json()
    stats_b = second.get("/stats").json()
    assert grade_b.status_code == 404
    assert summary_a.status_code == 200 and summary_b.status_code == 404
    assert job_a.status_code == 200 and job_b.status_code == 404
    assert [item["question"] for item in history_a] == ["A question"]
    assert [item["question"] for item in history_b] == ["B question"]
    assert stats_a["attempts"] == stats_b["attempts"] == 1
    assert [item["doc"] for item in stats_a["per_doc"]] == ["shared.pdf"]
    assert [item["doc"] for item in stats_b["per_doc"]] == ["B.pdf"]
    monkeypatch.setattr(main, "_indexed_documents", lambda: [{"id": "shared.pdf"}])
    monkeypatch.setattr(main.vectorstore, "delete_document", lambda _doc_id: None)
    delete_b = second.request("DELETE", "/documents/shared.pdf", json={"confirm": True})
    assert delete_b.status_code == 404
    delete_a = first.request("DELETE", "/documents/shared.pdf", json={"confirm": True})
    assert delete_a.status_code == 200
    print("resource / endpoint | A | B | result")
    print(f"quiz summary | {summary_a.status_code} | {summary_b.status_code} | B receives 404")
    print(f"question grade | owner recorded | {grade_b.status_code} | B receives 404")
    print(f"job poll | {job_a.status_code} | {job_b.status_code} | B receives 404")
    print(f"history list | {[row['question'] for row in history_a]} | {[row['question'] for row in history_b]} | isolated")
    print(f"stats list | attempts={stats_a['attempts']} docs={[row['doc'] for row in stats_a['per_doc']]} | attempts={stats_b['attempts']} docs={[row['doc'] for row in stats_b['per_doc']]} | isolated")
    print(f"document delete | {delete_a.status_code} | {delete_b.status_code} | B receives 404")
