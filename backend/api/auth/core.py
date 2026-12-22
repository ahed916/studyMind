from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from email_validator import EmailNotValidError, validate_email
from typing import Any
from uuid import uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError
from fastapi import HTTPException, Request

from app.config import settings
from core import db

ACCESS_COOKIE = "access_token"
REFRESH_COOKIE = "refresh_token"
CSRF_COOKIE = "csrf_token"
PASSWORD_HASHER = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2)
_DUMMY_HASH = PASSWORD_HASHER.hash("StudyMind-Dummy-Password-Not-For-Login-91!")
_DEV_SECRET = secrets.token_urlsafe(48)
_COMMON_PASSWORDS = {"password123", "1234567890", "qwerty12345", "password1", "letmein1234"}
_attempts: dict[str, deque[float]] = defaultdict(deque)
_failed_logins: dict[str, deque[float]] = defaultdict(deque)


def now() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def secret() -> str:
    value = settings.jwt_secret
    if settings.auth_env != "dev" and len(value.encode("utf-8")) < 32:
        raise RuntimeError("JWT_SECRET must contain at least 32 bytes outside AUTH_ENV=dev.")
    if settings.auth_env == "dev" and not value:
        return _DEV_SECRET
    return value


def normalize_email(value: str) -> str:
    try:
        return validate_email(value.strip(), check_deliverability=False).normalized.lower()
    except EmailNotValidError as exc:
        raise ValueError("Enter a valid email address.") from exc


def validate_password(password: str, email: str) -> None:
    if not 10 <= len(password) <= 128:
        raise ValueError("Password must be between 10 and 128 characters.")
    if password.casefold() in _COMMON_PASSWORDS:
        raise ValueError("Choose a less common password.")
    if password.casefold() == email.casefold():
        raise ValueError("Password must not equal your email.")


def hash_password(password: str) -> str:
    return PASSWORD_HASHER.hash(password)


def verify_password(encoded: str, password: str) -> bool:
    try:
        return PASSWORD_HASHER.verify(encoded, password)
    except (VerifyMismatchError, VerificationError):
        return False


def create_access_token(user_id: str, *, token_type: str = "access", jti: str | None = None) -> str:
    issued = int(time.time())
    return jwt.encode(
        {"sub": user_id, "jti": jti or str(uuid4()), "iat": issued,
         "exp": issued + settings.access_token_minutes * 60, "type": token_type},
        secret(), algorithm="HS256",
    )


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        claims = jwt.decode(token, secret(), algorithms=["HS256"], options={"require": ["sub", "jti", "iat", "exp", "type"]})
    except jwt.PyJWTError as exc:
        raise HTTPException(401, "Invalid session.") from exc
    if claims.get("type") != "access":
        raise HTTPException(401, "Invalid session.")
    return claims


def new_refresh_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def secret_hash() -> str:
    return hashlib.sha256(secret().encode("utf-8")).hexdigest()


def csrf_matches(request: Request) -> bool:
    cookie = request.cookies.get(CSRF_COOKIE, "")
    header = request.headers.get("X-CSRF-Token", "")
    return bool(cookie and header) and hmac.compare_digest(cookie, header)


def check_rate(key: str, *, limit: int = 30, seconds: int = 900) -> None:
    current = time.monotonic()
    entries = _attempts[key]
    while entries and current - entries[0] > seconds:
        entries.popleft()
    if len(entries) >= limit:
        raise HTTPException(429, "Too many attempts. Try again later.", headers={"Retry-After": str(max(1, int(seconds - (current - entries[0]))))})
    entries.append(current)


def check_ip_rate(request: Request, *, limit: int = 30) -> None:
    ip = request.client.host if request.client else "unknown"
    check_rate(f"auth-ip:{ip}", limit=limit)


def record_failure(email: str) -> bool:
    current = time.monotonic()
    entries = _failed_logins[email]
    while entries and current - entries[0] > 900:
        entries.popleft()
    entries.append(current)
    return len(entries) >= 5


def current_user(request: Request) -> dict[str, Any]:
    token = request.cookies.get(ACCESS_COOKIE)
    if not token:
        raise HTTPException(401, "Authentication required.")
    claims = decode_access_token(token)
    with db._connection() as connection:
        row = connection.execute(
            """SELECT u.id, u.email, u.display_name, u.role FROM users AS u
               JOIN sessions AS s ON s.user_id=u.id
               WHERE u.id=? AND u.is_active=1 AND s.id=? AND s.revoked_at IS NULL AND s.expires_at>?""",
            (claims["sub"], claims["jti"], iso(now())),
        ).fetchone()
    if row is None:
        raise HTTPException(401, "Authentication required.")
    return dict(row)


get_current_user = current_user
