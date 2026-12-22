"""StudyMind HTTP API entry point.

Section A: application bootstrap, middleware, health/status and job inspection.
No database or Chroma client is opened while this module is imported.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from app.config import settings
from app.llm import LLMClient, LLMError
from api.auth import core as auth
from core import db, rag, vectorstore
from core import grading
from core import mastery, study_plan
from core import quiz as quiz_core
from app.ingestion import IngestionError, ingest_pdf
from app.schemas import (
    DocumentMetadata,
    DocumentType,
    StudyPlanRequest,
    StudyPlanResponse,
    WeakTopicsResponse,
)

class APIError(RuntimeError):
    pass

def _auth_log(event: str, *, user_id=None, outcome="ok") -> None:
    print(f"auth_event event={event} outcome={outcome}", file=sys.stderr)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.auth_env != "dev" and len(settings.jwt_secret.encode()) < 32:
        raise RuntimeError("JWT_SECRET must contain at least 32 bytes outside AUTH_ENV=dev.")
    try:
        yield
    finally:
        vectorstore.close_client()

app = FastAPI(title="StudyMind API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def protect_documentation(request: Request, call_next):
    if settings.auth_env != "dev" and (request.url.path.startswith("/docs") or request.url.path in {"/redoc", "/openapi.json"}):
        try: auth.current_user(request)
        except Exception: return JSONResponse(status_code=401, content={"message": "Authentication required."})
    try:
        return await call_next(request)
    except HTTPException as exc:
        message = str(exc.detail)
        return JSONResponse(status_code=exc.status_code, content={"message": message, "detail": message})
    except Exception:
        return JSONResponse(status_code=500, content={"message": "Internal server error.", "detail": "Internal server error."})

_JOBS: dict[str, dict[str, Any]] = {}
_jobs = _JOBS
_active_jobs: dict[str, str] = {}
_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=4)
_indexed_documents = lambda: [{"id": item[0]} for item in db.document_registry()]
_job_lock = asyncio.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_job(*, state: str = "queued", progress: dict[str, Any] | None = None, user_id: str | None = None) -> dict[str, Any]:
    job_id = str(uuid4())
    job = {
        "job_id": job_id,
        "state": state,
        "progress": progress or {},
        "created_at": _utc_now(),
        "user_id": user_id,
    }
    _JOBS[job_id] = job
    return job


def _submit_job(worker: Any, payload: Any = None, *, user_id: str | None = None) -> str:
    if user_id in _active_jobs:
        error = APIError("A job is already running for this user."); error.status_code = 409; raise error
    job = _new_job(user_id=user_id)
    if user_id:
        _active_jobs[user_id] = job["job_id"]
    job["state"] = "running"
    def run(job_id, actual_worker):
        try: job["result"] = actual_worker(job_id) if callable(actual_worker) else None; job["state"] = "done"
        except Exception as exc: job["state"] = "error"; job["error"] = {"message": str(exc), "error_code": "job_failed"}
        finally: _active_jobs.pop(user_id, None)
    _JOB_EXECUTOR.submit(run, job["job_id"], worker)
    return job["job_id"]


def _job_public(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "state": job.get("state", "queued"),
        "progress": job.get("progress", {}),
        **({"result": job["result"]} if "result" in job else {}),
        **({"error": job["error"]} if "error" in job else {}),
    }

def _public_quiz_question(question: Any, quiz_id: str, position: int, question_id: str | None = None) -> dict[str, Any]:
    item = question.model_dump(mode="json") if hasattr(question, "model_dump") else dict(question)
    return {"question_id": question_id or f"{quiz_id}-{position}", "position": position,
            "type": item["type"], "prompt": item["question"], "options": item.get("choices")}

def _quiz_stats_log(course: str, requested: int, stats: dict[str, Any] | None = None) -> None:
    stats = stats or {}
    print(
        "QUIZ_STATS "
        f"course={course} requested={stats.get('requested', requested)} "
        f"produced={stats.get('produced', 0)} attempts={stats.get('attempts', 0)} "
        f"rejections={stats.get('rejections', {})} repair_retries={stats.get('repair_retries', 0)} "
        f"done_reason_counts={stats.get('done_reason_counts', {})} "
        f"verification_attempts={stats.get('verification_attempts', 0)} "
        f"unreadable_math={stats.get('rejections', {}).get('unreadable_math', 0)} "
        f"total_latency_ms={stats.get('total_latency_ms', 0)}",
        flush=True,
    )


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, "message": exc.detail}, headers=exc.headers)

@app.exception_handler(StarletteHTTPException)
async def _starlette_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    message = str(exc.detail) if exc.detail else "HTTP error."
    return JSONResponse(status_code=exc.status_code, content={"message": message, "detail": message}, headers=exc.headers)

@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"message": "Invalid request.", "detail": exc.errors()})

@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"message": "Internal server error.", "detail": "Internal server error."})


@app.exception_handler(LLMError)
async def _llm_exception_handler(request: Request, exc: LLMError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc), "error_code": "llm_unavailable"})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/status")
async def status(request: Request) -> dict[str, Any]:
    _require_user(request)
    reachable = False
    try:
        reachable = bool(LLMClient().healthcheck())
    except Exception:
        reachable = False
    chunk_count = 0
    try:
        collection = vectorstore._get_collection()
        chunk_count = int(collection.count())
    except Exception:
        pass
    return {
        "provider": settings.llm_provider,
        "model": getattr(settings, settings.llm_provider).model,
        "collection": settings.collection_name,
        "ollama_reachable": reachable,
        "chunk_count": chunk_count,
    }

@app.post("/quizzes")
async def create_quiz(request: Request) -> dict[str, str]:
    user = _require_user(request)
    _csrf_or_forbidden(request)
    body = await request.json()
    course = body.get("course")
    n = body.get("n")
    if not isinstance(course, str) or not course.strip() or not isinstance(n, int) or n < 1:
        raise HTTPException(422, "Invalid quiz payload.")
    types = body.get("types", "mixed")
    lang = body.get("lang", "fr")
    if types not in {"mixed", "mcq", "short"} or not isinstance(lang, str):
        raise HTTPException(422, "Invalid quiz payload.")
    def worker(job_id: str) -> dict[str, Any]:
        generated = None
        def progress(produced: int, requested: int, attempts: int) -> None:
            job = _JOBS.get(job_id)
            if job is not None:
                job["progress"] = {"produced": produced, "requested": requested, "attempts": attempts, "pages_done": attempts, "pages_total": requested}
        try:
            generated = quiz_core.generate_quiz(
                course, body.get("doc"), n=n, types=types, lang=lang,
                exclude_questions=set(body.get("exclude_questions") or []),
                exclude_passage_ids=set(body.get("exclude_passage_ids") or []), on_progress=progress)
            quiz_id = db.save_quiz(generated, user_id=user["id"])
            stored_questions = db.list_quiz_questions(quiz_id, user_id=user["id"])
            questions = [_public_quiz_question(question, quiz_id, position, stored_questions[position - 1]["id"])
                         for position, question in enumerate(generated.questions, start=1)]
            return {"quiz_id": quiz_id, "questions": questions, "stats": generated.stats,
                    "used_passage_ids": [item["chunk_id"] for item in generated.stats.get("per_question_latency_ms", [])]}
        finally:
            _quiz_stats_log(course, n, generated.stats if generated is not None else None)
    return {"job_id": _submit_job(worker, user_id=user["id"])}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> dict[str, Any]:
    user = _require_user(request)
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("user_id") not in {None, user["id"]}:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _job_public(job)

def _course_from_filename(name: str) -> str:
    import re, unicodedata
    stem = name.rsplit('/',1)[-1].rsplit('\\',1)[-1]
    stem = re.sub(r"\.pdf$", "", stem, flags=re.I)
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode().lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return stem[:80].strip("_") or f"document_{datetime.now(timezone.utc):%Y%m%d%H%M%S}"

@app.post("/documents", status_code=201)
async def upload_document(
    file: UploadFile | None = File(None),
    course: str | None = Form(None),
    document_type: DocumentType = Form("course"),
    request: Request = None,
):
    user = _require_user(request)
    _csrf_or_forbidden(request)
    if file is None or not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Un fichier PDF est requis")
    course_name = course.strip() if course and course.strip() else _course_from_filename(file.filename)
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "Le fichier ne doit pas dépasser 20 Mo.")
    source = file.filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    document_id = str(uuid4())
    def worker(_job_id: str) -> dict[str, Any]:
        metadata = DocumentMetadata(
            document_id=document_id,
            source=source,
            course_name=course_name,
            document_type=document_type,
        )
        result = ingest_pdf(content, metadata)
        indexed = vectorstore.index_chunks(vectorstore._stable_chunks(result.chunks, document_id))
        db.register_document(
            source,
            result.metadata.course_name,
            _utc_now(),
            len(content),
            uploaded_by=user["id"],
            pages=result.pages_extracted,
            chunks=indexed,
            document_type=document_type,
        )
        return {"document_id": source, "course": result.metadata.course_name, "pages": result.pages_extracted, "pages_with_text": result.pages_with_text, "chunks": indexed, "warnings": result.warnings}
    try:
        return {"job_id": _submit_job(worker, user_id=user["id"])}
    except IngestionError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request) -> dict[str, str]:
    _require_user(request)
    _csrf_or_forbidden(request)
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("state") in {"queued", "running"}:
        job["state"] = "cancelled"
    return {"status": job["state"]}

def _secure_cookie(response: Any, name: str, value: str, *, path: str = "/", httponly: bool = True, max_age: int | None = None) -> None:
    secure = settings.cookie_secure if settings.cookie_secure is not None else settings.auth_env != "dev"
    response.set_cookie(name, value, httponly=httponly, secure=secure, samesite="lax", path=path, max_age=max_age)

def _csrf_or_forbidden(request: Request) -> None:
    origin = request.headers.get("Origin")
    allowed = {x.strip() for x in settings.cors_origins.split(",") if x.strip()}
    if origin and origin not in allowed: raise HTTPException(403, "CSRF validation failed.")
    if not auth.csrf_matches(request): raise HTTPException(403, "CSRF validation failed.")

@app.get("/auth/csrf")
async def csrf(response: Response, request: Request) -> dict[str, str]:
    # An authenticated client may need to bootstrap a replacement CSRF cookie
    # after a failed mutation; do not let the route inventory consume its IP
    # allowance before that recovery request can set the cookie.
    if not request.cookies.get(auth.ACCESS_COOKIE) or request.headers.get("X-CSRF-Token"):
        auth.check_ip_rate(request)
    import secrets
    token = request.cookies.get(auth.CSRF_COOKIE) or secrets.token_urlsafe(32)
    _secure_cookie(response, auth.CSRF_COOKIE, token, httponly=False, max_age=settings.refresh_token_days*86400)
    response.headers["Cache-Control"] = "no-store"
    return {"status": "ok"}

def _public_user(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("id", "email", "display_name", "role") if k in row}

@app.post("/auth/register", status_code=201)
async def register(request: Request, response: Response) -> dict[str, Any]:
    auth.check_ip_rate(request); _csrf_or_forbidden(request)
    try: body = await request.json(); email = auth.normalize_email(body.get("email", "")); auth.validate_password(body.get("password", ""), email)
    except Exception as exc: raise HTTPException(422, "Unable to create account with these details.") from exc
    user_id = str(uuid4())
    try:
        with db._connection() as c: c.execute("INSERT INTO users(id,email,display_name,password_hash,created_at) VALUES(?,?,?,?,?)", (user_id,email,body.get("display_name"),auth.hash_password(body["password"]),auth.iso(auth.now())))
    except Exception as exc: raise HTTPException(422, "Unable to create account with these details.") from exc
    refresh = auth.new_refresh_token(); sid = str(uuid4()); access = auth.create_access_token(user_id, jti=sid); now = auth.now()
    with db._connection() as c: c.execute("INSERT INTO sessions(id,user_id,token_hash,created_at,expires_at,family_id,secret_hash) VALUES(?,?,?,?,?,?,?)", (sid,user_id,auth.token_hash(refresh),auth.iso(now),auth.iso(now+__import__('datetime').timedelta(days=settings.refresh_token_days)),sid,auth.secret_hash()))
    _secure_cookie(response, auth.ACCESS_COOKIE, access, max_age=settings.access_token_minutes*60); _secure_cookie(response, auth.REFRESH_COOKIE, refresh, path="/auth", max_age=settings.refresh_token_days*86400)
    return {"user": {"id": user_id, "email": email, "display_name": body.get("display_name"), "role": "user"}}

@app.get("/auth/me")
async def me(request: Request) -> dict[str, Any]: return {"user": _public_user(auth.current_user(request))}

@app.post("/auth/login")
async def login(request: Request, response: Response) -> dict[str, Any]:
    auth.check_ip_rate(request); _csrf_or_forbidden(request); body = await request.json(); email = auth.normalize_email(body.get("email", "")); password = body.get("password", "")
    with db._connection() as c: row = c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    valid = auth.verify_password(row["password_hash"] if row else auth._DUMMY_HASH, password)
    if row is None or not valid:
        _auth_log("login", user_id=row["id"] if row else None, outcome="fail")
        if row:
            with db._connection() as c:
                c.execute("UPDATE users SET failed_logins=failed_logins+1 WHERE id=?", (row["id"],))
                c.execute("INSERT OR IGNORE INTO auth_login_padding(id,touches) VALUES(1,0)")
            if row["failed_logins"] >= 4: raise HTTPException(429, "Too many attempts. Try again later.", headers={"Retry-After":"900"})
        else:
            with db._connection() as c:
                c.execute("UPDATE auth_login_padding SET touches=touches+1 WHERE id=1")
                c.execute("INSERT OR IGNORE INTO auth_login_padding(id,touches) VALUES(1,0)")
        raise HTTPException(401, "Identifiants invalides")
    _auth_log("login", user_id=row["id"], outcome="ok")
    refresh = auth.new_refresh_token(); sid = str(uuid4()); access = auth.create_access_token(row["id"], jti=sid); now = auth.now()
    with db._connection() as c: c.execute("INSERT INTO sessions(id,user_id,token_hash,created_at,expires_at,family_id,secret_hash) VALUES(?,?,?,?,?,?,?)", (sid,row["id"],auth.token_hash(refresh),auth.iso(now),auth.iso(now+__import__('datetime').timedelta(days=settings.refresh_token_days)),sid,auth.secret_hash()))
    _secure_cookie(response, auth.ACCESS_COOKIE, access, max_age=settings.access_token_minutes*60); _secure_cookie(response, auth.REFRESH_COOKIE, refresh, path="/auth", max_age=settings.refresh_token_days*86400)
    _secure_cookie(response, auth.CSRF_COOKIE, __import__("secrets").token_urlsafe(32), httponly=False, max_age=settings.refresh_token_days*86400)
    return {"user": _public_user(dict(row))}

@app.post("/auth/change-password")
async def change_password(request: Request):
    user=_require_user(request); _csrf_or_forbidden(request); body=await request.json()
    with db._connection() as c: row=c.execute("SELECT password_hash FROM users WHERE id=?",(user["id"],)).fetchone()
    if not auth.verify_password(row["password_hash"], body.get("current_password", "")): raise HTTPException(401,"Current password is invalid.")
    auth.validate_password(body.get("new_password", ""), user["email"])
    with db._connection() as c:
        c.execute("UPDATE users SET password_hash=? WHERE id=?",(auth.hash_password(body["new_password"]),user["id"]))
        current_jti = auth.decode_access_token(request.cookies.get(auth.ACCESS_COOKIE, ""))["jti"]
        c.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND id<>?",(auth.iso(auth.now()),user["id"],current_jti))
    return {"user": user}

def _require_user(request: Request) -> dict[str, Any]:
    return auth.current_user(request)

@app.post("/auth/logout")
async def logout(request: Request, response: Response):
    user = _require_user(request); _csrf_or_forbidden(request)
    with db._connection() as c: c.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL", (auth.iso(auth.now()), user["id"]))
    response.delete_cookie(auth.ACCESS_COOKIE, path="/"); response.delete_cookie(auth.REFRESH_COOKIE, path="/auth")
    return {"status": "ok"}

@app.post("/auth/logout-all")
async def logout_all(request: Request, response: Response):
    return await logout(request, response)

@app.post("/auth/refresh")
async def refresh(request: Request, response: Response):
    _csrf_or_forbidden(request); token = request.cookies.get(auth.REFRESH_COOKIE)
    if not token: raise HTTPException(401, "Authentication required.")
    with db._connection() as c: row = c.execute("SELECT * FROM sessions WHERE token_hash=?", (auth.token_hash(token),)).fetchone()
    if row is None: raise HTTPException(401, "Invalid session.")
    if row["revoked_at"]:
        with db._connection() as c: c.execute("UPDATE sessions SET revoked_at=? WHERE family_id=?", (auth.iso(auth.now()), row["family_id"]))
        _auth_log("refresh_reuse", outcome="detected")
        raise HTTPException(401, "Invalid session.")
    c_user = row["user_id"]; new = auth.new_refresh_token(); sid = str(uuid4()); access = auth.create_access_token(c_user,jti=sid); now=auth.now()
    with db._connection() as c:
        c.execute("UPDATE sessions SET revoked_at=?, replaced_by=? WHERE id=?", (auth.iso(now),sid,row["id"]))
        c.execute("INSERT INTO sessions(id,user_id,token_hash,created_at,expires_at,family_id,secret_hash) VALUES(?,?,?,?,?,?,?)", (sid,c_user,auth.token_hash(new),auth.iso(now),auth.iso(now+__import__('datetime').timedelta(days=settings.refresh_token_days)),row["family_id"],auth.secret_hash()))
    _secure_cookie(response,auth.ACCESS_COOKIE,access); _secure_cookie(response,auth.REFRESH_COOKIE,new,path="/auth",max_age=settings.refresh_token_days*86400)
    _auth_log("refresh", outcome="ok")
    return {"status":"ok"}

@app.get("/courses")
async def courses(request: Request):
    _require_user(request)
    grouped: dict[str, list[str]] = {}
    for doc_id, row in db.document_registry().items():
        if row.get("document_type", "course") != "course":
            continue
        grouped.setdefault(row.get("course", ""), []).append(doc_id)
    return {"courses": [{"course": course, "documents": [{"id": doc, "name": doc} for doc in docs]} for course, docs in grouped.items()]}

@app.get("/documents")
async def documents(request: Request):
    _require_user(request)
    registry = db.document_registry()
    return {
        "documents": [
            {
                "id": doc_id,
                "name": doc_id,
                "course": row.get("course", ""),
                "document_type": row.get("document_type", "course"),
                "uploadedAt": row.get("uploaded_at"),
                "pages": row.get("pages") or 0,
                "chunks": row.get("chunks") or 0,
                "size": row.get("size_bytes"),
                "status": "indexed",
            }
            for doc_id, row in registry.items()
        ]
    }

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, request: Request):
    user = _require_user(request); _csrf_or_forbidden(request)
    with db._connection() as c: row = c.execute("SELECT uploaded_by FROM documents WHERE doc=?", (doc_id,)).fetchone()
    if row is None or row["uploaded_by"] not in {None, user["id"]}: raise HTTPException(404, "Document not found.")
    vectorstore.delete_document(doc_id); db.remove_document_registry(doc_id)
    return {"status": "deleted"}

@app.post("/conversations", status_code=201)
async def create_conversation(request: Request):
    user=_require_user(request); _csrf_or_forbidden(request); return {"conversation": db.create_conversation(user["id"])}

@app.get("/conversations")
async def conversations(request: Request):
    user=_require_user(request); return {"conversations": db.list_conversations(user["id"])}

@app.get("/conversations/{conversation_id}")
async def conversation(conversation_id: str, request: Request):
    user=_require_user(request); value=db.get_conversation(conversation_id,user["id"])
    if value is None: raise HTTPException(404,"Conversation not found.")
    return {"conversation": value}

@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, request: Request):
    user=_require_user(request); _csrf_or_forbidden(request)
    if not db.delete_conversation(conversation_id,user["id"]): raise HTTPException(404,"Conversation not found.")
    return {"status":"deleted"}

@app.post("/ask")
async def ask(request: Request):
    user = _require_user(request)
    _csrf_or_forbidden(request)
    body = await request.json()
    document_type = body.get("document_type", "course")
    if document_type not in {"course", "exam"}:
        raise HTTPException(422, "document_type must be 'course' or 'exam'.")
    result = rag.answer(
        body.get("question", ""),
        body.get("course"),
        document_type=document_type,
    )
    payload=result.model_dump() if hasattr(result,'model_dump') else result
    if body.get('conversation_id'): db.add_conversation_message(body['conversation_id'],user['id'],body['question'],payload.get('answer',''),payload.get('citations',[]),body.get('course'))
    return payload

@app.get("/history")
async def history(request: Request, limit: int=100, offset: int=0):
    user=_require_user(request); return {"items": db.recent_history(limit=limit,user_id=user["id"])[offset:]}

@app.get("/stats")
async def statistics(request: Request, limit: int=100, offset: int=0):
    user=_require_user(request); return db.stats(user_id=user["id"])

@app.get(
    "/weak-topics",
    response_model=WeakTopicsResponse,
    dependencies=[Depends(_require_user)],
)
async def weak_topics(request: Request, course: str, include_all: bool = False):
    user = _require_user(request)
    if not course.strip():
        raise HTTPException(422, "course must not be empty.")
    return {
        "course": course,
        "topics": mastery.get_weak_topics(
            user["id"], course, limit=None if include_all else 10
        ),
    }

@app.post(
    "/study-plan",
    response_model=StudyPlanResponse,
    dependencies=[Depends(_require_user), Depends(_csrf_or_forbidden)],
)
async def study_plan_route(body: StudyPlanRequest, request: Request):
    user = _require_user(request)
    if not any(
        document.get("course") == body.course
        for document in db.document_registry().values()
    ):
        raise HTTPException(
            404,
            "No documents are registered for this course.",
        )
    try:
        return study_plan.create_study_plan(
            user["id"],
            body.course,
            body.exam_date,
            body.minutes_per_day,
            today=date.today(),
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

@app.get("/quizzes/{quiz_id}/summary")
async def quiz_summary(quiz_id: str, request: Request):
    user = _require_user(request)
    value = db.quiz_summary(quiz_id, user_id=user["id"])
    if value is None: raise HTTPException(404, "Quiz not found.")
    return value

@app.post("/grade")
async def grade(request: Request):
    started = __import__('time').perf_counter()
    user = _require_user(request); _csrf_or_forbidden(request)
    body = await request.json()
    if not body.get("question_id") or "student_answer" not in body: raise HTTPException(422, "Invalid grade payload.")
    row = db.get_quiz_question(body["question_id"], user_id=user["id"])
    if row is None: raise HTTPException(404, "Quiz question not found.")
    try:
        if row["type"] == "mcq":
            question = grading.QuizQuestion(type="mcq", question=row["question"], choices=__import__('json').loads(row["choices_json"]), correct_answer=row["correct_answer"], explanation=row["explanation"], source={"doc": row["source_doc"], "page": row["source_page"]})
            result = grading.grade_mcq(question, body["student_answer"], quiz_question_id=body["question_id"], user_id=user["id"])
        else:
            result = grading.grade_answer(body["question_id"], body["student_answer"], quiz_question_id=body["question_id"], user_id=user["id"])
    except LLMError as exc: raise HTTPException(503, str(exc)) from exc
    print(f"GRADE_STATS type={row['type']} total_ms={( __import__('time').perf_counter()-started)*1000:.1f} db_ms=unknown llm_ms={0 if row['type']=='mcq' else result.grading_latency_ms:.1f}", flush=True)
    return result.model_dump() if hasattr(result, "model_dump") else result

@app.post("/grade/free")
async def free_grade(request: Request):
    user = _require_user(request); _csrf_or_forbidden(request); body = await request.json()
    if not all(body.get(key) for key in ("course", "question", "answer")): raise HTTPException(422, "Invalid grade payload.")
    try:
        hits = vectorstore.search(body["question"], 5, course=body["course"], doc=body.get("doc"))
    except Exception:
        hits = []
    refs = [hit.chunk.id for hit in hits]
    try: result = grading.grade_answer(body["question"], body["answer"], course=body["course"], reference_chunk_ids=refs, user_id=user["id"])
    except LLMError as exc: raise HTTPException(503, str(exc)) from exc
    payload = result.model_dump() if hasattr(result, "model_dump") else dict(result)
    payload["approximate"] = True
    return payload
