from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api import main
from api.auth import core as auth
from app.config import settings


AUTH_EXEMPT_PATHS = {
    "/health",
    "/auth/register",
    "/auth/login",
    "/auth/refresh",
    "/auth/csrf",
}
STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
OWNERSHIP_PATHS = {
    "/jobs/{job_id}",
    "/documents/{doc_id}",
    "/grade",
    "/quizzes/{quiz_id}/summary",
}


def _probe_path(path: str) -> str:
    return path.replace("{job_id}", "inventory-missing-job").replace(
        "{doc_id}", "inventory-missing.pdf"
    ).replace("{quiz_id}", "00000000-0000-4000-8000-000000000001")


def _routes():
    for route in main.app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path and methods:
            for method in sorted(methods):
                if method not in {"HEAD", "OPTIONS"}:
                    yield path, method


def test_route_inventory_requires_auth_and_csrf(monkeypatch, tmp_path: Path, capsys):
    monkeypatch.setattr(settings, "database_path", tmp_path / "route-inventory.db")
    monkeypatch.setattr(settings, "auth_env", "dev")
    unauthenticated = TestClient(main.app)
    authenticated = TestClient(main.app, base_url="https://testserver", headers={"Origin": "http://localhost:5173"})
    table = ["route | method | auth required | csrf required | ownership check"]
    failures: list[str] = []

    # Register a test account so state-changing protected routes can be checked
    # after authentication, independently of their body validation or handlers.
    authenticated.get("/auth/csrf")
    authenticated.headers["X-CSRF-Token"] = authenticated.cookies["csrf_token"]
    register = authenticated.post(
        "/auth/register",
        json={"email": "route-inventory@example.com", "password": "Correct-Horse-972!"},
    )
    assert register.status_code == 201

    docs_are_public = settings.auth_env == "dev"
    for path, method in _routes():
        docs_route = path.startswith(("/docs", "/redoc", "/openapi.json"))
        exempt = path in AUTH_EXEMPT_PATHS or (docs_route and docs_are_public)
        auth_required = not exempt
        csrf_required = method in STATE_CHANGING_METHODS
        ownership_check = path in OWNERSHIP_PATHS
        table.append(
            f"{path} | {method} | {'yes' if auth_required else ('no (anonymous by design: CSRF bootstrap)' if path == '/auth/csrf' else 'no')} | "
            f"{'yes' if csrf_required else 'no'} | {'yes' if ownership_check else 'no'}"
        )

        if auth_required:
            response = unauthenticated.request(method, _probe_path(path))
            if response.status_code != 401:
                failures.append(f"{method} {path}: unauthenticated returned {response.status_code}, expected 401")
        elif docs_route and docs_are_public:
            response = unauthenticated.request(method, _probe_path(path))
            if response.status_code != 200:
                failures.append(f"{method} {path}: dev docs returned {response.status_code}, expected 200")

        if csrf_required:
            authenticated.headers.pop("X-CSRF-Token", None)
            authenticated.cookies.delete("csrf_token", path="/")
            response = authenticated.request(method, _probe_path(path), files={"file": ("probe.pdf", b"", "application/pdf")} if path == "/documents" else None)
            if response.status_code != 403:
                failures.append(f"{method} {path}: missing CSRF returned {response.status_code}, expected 403")
            authenticated.get("/auth/csrf")
            authenticated.headers["X-CSRF-Token"] = authenticated.cookies["csrf_token"]

    print("\n".join(table))
    assert not failures, "\n".join(failures)


def test_documentation_routes_require_auth_outside_dev(monkeypatch):
    monkeypatch.setattr(settings, "auth_env", "prod")
    monkeypatch.setattr(settings, "jwt_secret", "documentation-test-secret-longer-than-32-bytes")
    client = TestClient(main.app)
    for path in ("/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 401


def test_anonymous_csrf_bootstrap_has_limited_side_effects_and_ip_rate_limit(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(settings, "database_path", tmp_path / "csrf-bootstrap.db")
    monkeypatch.setattr(settings, "auth_env", "dev")
    auth._attempts.clear()
    checks = []
    real_check_rate = auth.check_rate

    def record_rate_check(key: str, *, limit: int = 30, seconds: int = 900):
        checks.append((key, limit, seconds))
        return real_check_rate(key, limit=limit, seconds=seconds)

    monkeypatch.setattr(auth, "check_rate", record_rate_check)
    client = TestClient(main.app, base_url="https://testserver", headers={"Origin": "http://localhost:5173"})
    with __import__("core.db", fromlist=["_connection"])._connection() as connection:
        before = {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("users", "sessions", "quizzes", "quiz_results", "answer_history")
        }

    response = client.get("/auth/csrf")
    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-store"
    assert response.json() == {"status": "ok"}
    set_cookies = response.headers.get_list("set-cookie")
    assert len(set_cookies) == 1 and set_cookies[0].startswith("csrf_token=")
    assert "access_token=" not in "\n".join(set_cookies)
    assert "refresh_token=" not in "\n".join(set_cookies)
    assert not any(key in response.text.lower() for key in ("token", "user", "session", "jti", "access", "refresh"))
    assert checks and checks[-1][0].startswith("auth-ip:")

    with __import__("core.db", fromlist=["_connection"])._connection() as connection:
        after = {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in before
        }
    assert after == before

    client.headers["X-CSRF-Token"] = client.cookies["csrf_token"]
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert client.request(method, "/auth/csrf").status_code == 405

    email = "csrf-rate-check@example.com"
    client.headers["X-CSRF-Token"] = client.cookies["csrf_token"]
    assert client.post("/auth/register", json={"email": email, "password": "Rate-Check-Password-785!"}).status_code == 201
    client.headers["X-CSRF-Token"] = client.cookies["csrf_token"]
    assert client.post("/auth/login", json={"email": email, "password": "Rate-Check-Password-785!"}).status_code == 200
    ip_keys = {key for key, _limit, _seconds in checks if key.startswith("auth-ip:")}
    assert len(ip_keys) == 1
    for _ in range(27):
        assert client.get("/auth/csrf").status_code == 200
    limited = client.get("/auth/csrf")
    assert limited.status_code == 429 and limited.headers.get("Retry-After")


def test_login_register_and_refresh_require_matching_csrf(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(settings, "database_path", tmp_path / "csrf-auth-flows.db")
    monkeypatch.setattr(settings, "auth_env", "dev")
    auth._attempts.clear()
    origin = "http://localhost:5173"
    client = TestClient(main.app, base_url="https://testserver", headers={"Origin": origin})
    email = "csrf-flow@example.com"
    password = "Correct-Horse-972!"
    client.get("/auth/csrf")
    cookie = client.cookies[auth.CSRF_COOKIE]
    register_body = {"email": email, "password": password}
    login_body = {"email": email, "password": password}

    for endpoint, body in (("/auth/register", register_body), ("/auth/login", login_body), ("/auth/refresh", None)):
        assert client.request("POST", endpoint, json=body).status_code == 403
        client.headers["X-CSRF-Token"] = "mismatch"
        assert client.request("POST", endpoint, json=body).status_code == 403

    client.headers["X-CSRF-Token"] = cookie
    assert client.post("/auth/register", json=register_body).status_code == 201
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    assert client.post("/auth/login", json=login_body).status_code == 200
    client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
    assert client.post("/auth/refresh").status_code == 200


def test_print_redacted_auth_cookie_headers_for_dev_and_prod(monkeypatch, tmp_path: Path, capsys):
    cases = (("dev", False), ("prod", True))
    for index, (environment, secure) in enumerate(cases):
        monkeypatch.setattr(settings, "database_path", tmp_path / f"cookies-{environment}.db")
        monkeypatch.setattr(settings, "auth_env", environment)
        monkeypatch.setattr(settings, "jwt_secret", "cookie-evidence-test-secret-at-least-32-bytes")
        monkeypatch.setattr(settings, "cookie_secure", secure)
        auth._attempts.clear()
        client = TestClient(main.app, base_url="https://testserver", headers={"Origin": "http://localhost:5173"})
        client.get("/auth/csrf")
        client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
        registered = client.post(
            "/auth/register",
            json={"email": f"cookie-{index}@example.com", "password": "Cookie-Evidence-Password-814!"},
        )
        assert registered.status_code == 201
        client.headers["X-CSRF-Token"] = client.cookies[auth.CSRF_COOKIE]
        response = client.post(
            "/auth/login",
            json={"email": f"cookie-{index}@example.com", "password": "Cookie-Evidence-Password-814!"},
        )
        assert response.status_code == 200
        headers = response.headers.get_list("set-cookie")
        assert len(headers) == 3
        redacted = []
        for raw in headers:
            cookie_name, *attributes = raw.split(";")
            name = cookie_name.split("=", 1)[0]
            line = f"{name}=<REDACTED>" + "".join(f";{attribute}" for attribute in attributes)
            redacted.append(line)
            lowered = line.lower()
            assert "samesite=lax" in lowered
            assert f"secure" in lowered if secure else "secure" not in lowered
            if name == auth.ACCESS_COOKIE:
                assert "httponly" in lowered and "path=/" in lowered and "max-age=900" in lowered
            elif name == auth.REFRESH_COOKIE:
                assert "httponly" in lowered and "path=/auth" in lowered and "max-age=604800" in lowered
            else:
                assert name == auth.CSRF_COOKIE
                assert "httponly" not in lowered and "path=/" in lowered and "max-age=604800" in lowered
        print(f"AUTH_ENV={environment} COOKIE_SECURE={str(secure).lower()} status={response.status_code}")
        for line in redacted:
            print(line)
