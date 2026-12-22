"""Protocol-level tests for the MCP stdio server."""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


BACKEND_DIR = Path(__file__).resolve().parents[1]
SERVER_FILE = BACKEND_DIR / "mcp_server" / "server.py"
PYTHON = BACKEND_DIR / ".venv" / "Scripts" / "python.exe"
MOCK_SERVER_FILE = Path(__file__).with_name("mcp_server_mock_process.py")


def _payload(result) -> dict:
    assert not result.isError
    if result.structuredContent is not None:
        return result.structuredContent
    return json.loads(result.content[0].text)


def test_mcp_grade_answer_updates_mastery_on_temporary_storage(
    monkeypatch, tmp_path
) -> None:
    from app.config import settings
    from app.llm import GenerationResult
    from core import db, grading
    from core.mastery import get_weak_topics
    from mcp_server import server as mcp_server

    db_path = tmp_path / "mcp-mastery.sqlite3"
    user_id = "mcp-test-user"
    monkeypatch.setattr(settings, "database_path", db_path)
    monkeypatch.setattr(settings, "mcp_user_id", user_id)
    with db._connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                "mcp-test-user@example.test",
                "unused",
                "2026-12-20T12:00:00+00:00",
            ),
        )

    reference = grading._Reference(
        course="Python",
        doc="cours.pdf",
        question_id=None,
        quiz_id=None,
        expected_answer="Une réponse.",
        source_doc="cours.pdf",
        source_page=1,
        chunk_id="chunk-1",
        passage_text="Le passage confirme la réponse.",
        notion="boucles",
    )
    monkeypatch.setattr(
        grading,
        "_retrieve_reference",
        lambda *_args, **_kwargs: reference,
    )
    monkeypatch.setattr(
        grading,
        "_parse_grading",
        lambda _content: {
            "model_score_0_10": 10,
            "quote": "Le passage confirme la réponse.",
            "key_points": [],
            "feedback": "Bonne réponse.",
        },
    )
    monkeypatch.setattr(
        grading,
        "_validate_response",
        lambda *_args, **_kwargs: (
            None,
            [
                {
                    "point": "La réponse correspond.",
                    "status": "present",
                    "student_span": "Une réponse.",
                }
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        grading, "_select_supporting_quote", lambda *_args: "Le passage confirme la réponse."
    )
    monkeypatch.setattr(
        grading, "_embedding_similarities", lambda *_args: (1.0, 1.0)
    )

    class MockLLM:
        def generate_with_metadata(self, *_args, **_kwargs):
            return GenerationResult(content="{}", done_reason="stop")

    monkeypatch.setattr(grading, "LLMClient", MockLLM)

    result = asyncio.run(
        mcp_server.grade_answer(
            question_id=None,
            student_answer="Une réponse.",
            question="Question ?",
            course="Python",
        )
    )

    assert result["status"] == "graded"
    topics = get_weak_topics(user_id, "Python", db_path=db_path)
    assert len(topics) == 1
    assert topics[0]["notion"] == "boucles"
    assert topics[0]["box"] == 2
    assert topics[0]["attempts"] == 1
    assert topics[0]["correct"] == 1


def test_mcp_mastery_and_study_plan_tools_use_temporary_storage(
    monkeypatch, tmp_path
) -> None:
    from app.config import settings
    from core import db
    from core.mastery import update_mastery
    from mcp_server import server as mcp_server

    db_path = tmp_path / "mcp-plan.sqlite3"
    user_id = "mcp-plan-user"
    monkeypatch.setattr(settings, "database_path", db_path)
    monkeypatch.setattr(settings, "mcp_user_id", user_id)
    with db._connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                "mcp-plan-user@example.test",
                "unused",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    update_mastery(
        user_id,
        "Python",
        "boucles",
        0.0,
        datetime.now(timezone.utc) - timedelta(days=3),
        db_path=db_path,
    )

    topics = asyncio.run(mcp_server.get_weak_topics("Python"))
    plan = asyncio.run(
        mcp_server.create_study_plan(
            "Python",
            (date.today() + timedelta(days=2)).isoformat(),
            30,
        )
    )

    assert topics["status"] == "ok"
    assert topics["topics"][0]["notion"] == "boucles"
    assert plan["status"] == "ok"
    assert len(plan["plan"]["days"]) == 3
    assert plan["plan"]["days"][0]["notions"] == ["boucles"]


def _stdio_params_with_mastery(tmp_path, user_id: str):
    from core import db
    from core.mastery import update_mastery

    db_path = tmp_path / f"{user_id}.sqlite3"
    with db._connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                f"{user_id}@example.test",
                "unused",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    update_mastery(
        user_id,
        "Python",
        "boucles",
        0.0,
        datetime.now(timezone.utc) - timedelta(days=3),
        db_path=db_path,
    )
    env = os.environ.copy()
    env["DB_PATH"] = str(db_path)
    env["MCP_USER_ID"] = user_id
    return StdioServerParameters(
        command=str(PYTHON),
        args=[str(SERVER_FILE)],
        cwd=str(BACKEND_DIR),
        env=env,
    )


def test_stdio_get_weak_topics_returns_real_mastery_from_temporary_sqlite(tmp_path):
    async def verify_tool() -> None:
        params = _stdio_params_with_mastery(tmp_path, "stdio-weak-user")
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = _payload(
                    await session.call_tool(
                        "get_weak_topics", {"course": "Python"}
                    )
                )
                assert result["status"] == "ok"
                assert result["topics"][0]["notion"] == "boucles"
                assert result["topics"][0]["attempts"] == 1
                assert result["topics"][0]["box"] == 1

    asyncio.run(verify_tool())


def test_stdio_create_study_plan_returns_due_notion_and_all_days(tmp_path):
    async def verify_tool() -> None:
        params = _stdio_params_with_mastery(tmp_path, "stdio-plan-user")
        exam_date = date.today() + timedelta(days=3)
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = _payload(
                    await session.call_tool(
                        "create_study_plan",
                        {
                            "course": "Python",
                            "exam_date": exam_date.isoformat(),
                            "minutes_per_day": 30,
                        },
                    )
                )
                assert result["status"] == "ok"
                plan = result["plan"]
                assert len(plan["days"]) == 4
                assert plan["days"][0]["notions"] == ["boucles"]
                assert plan["days"][-1]["focus"] == "general_review"

    asyncio.run(verify_tool())


def test_passage_resources_list_and_read_course_chunks_only(monkeypatch) -> None:
    from app.schemas import DocumentChunk
    from core import vectorstore
    from mcp_server import server as mcp_server

    chunks = [
        DocumentChunk(
            id="course-chunk",
            document_id="course-doc",
            content="Passage authentique du cours.",
            page_number=2,
            course_name="Python avancé",
            document_type="course",
            source="python.pdf",
        ),
        DocumentChunk(
            id="exam-chunk",
            document_id="exam-doc",
            content="Passage d’examen.",
            page_number=1,
            course_name="Python avancé",
            document_type="exam",
            source="exam.pdf",
        ),
    ]
    monkeypatch.setattr(
        vectorstore,
        "list_course_chunks",
        lambda course: [chunk for chunk in chunks if course is None or chunk.course_name == course],
    )

    course_listing = json.loads(asyncio.run(mcp_server.indexed_courses()))
    passage_listing = json.loads(
        asyncio.run(mcp_server.course_passages("Python avancé"))
    )

    assert course_listing == [
        {
            "course": "Python avancé",
            "uri": "studymind://course/Python%20avanc%C3%A9/passages",
        }
    ]
    assert passage_listing["count"] == 1
    assert passage_listing["passages"] == [
        {
            "chunk_id": "course-chunk",
            "document": "python.pdf",
            "page": 2,
            "passage": "Passage authentique du cours.",
        }
    ]


def test_mcp_search_and_passage_resources_exclude_exam_chunks(
    monkeypatch,
) -> None:
    from app.config import settings
    from app.schemas import DocumentChunk
    from core import vectorstore
    from mcp_server import server as mcp_server

    monkeypatch.setattr(settings, "hybrid_search_enabled", True)
    monkeypatch.setattr(
        vectorstore,
        "embed_texts",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )
    exam_chunk = DocumentChunk(
        id="exam-only-chunk",
        document_id="exam-only-document",
        content="EXAM-ONLY-CONFIDENTIAL: QuasarXylophone.",
        page_number=1,
        course_name="Python",
        document_type="exam",
        source="exam.pdf",
    )
    assert vectorstore.index_chunks([exam_chunk]) == 1

    search_result = asyncio.run(
        mcp_server.search_course("What is QuasarXylophone?", course="Python")
    )
    grade_result = asyncio.run(
        mcp_server.grade_answer(
            question_id=None,
            student_answer="It is an exam concept.",
            question="What is QuasarXylophone?",
            course="Python",
        )
    )
    course_listing = json.loads(asyncio.run(mcp_server.indexed_courses()))

    assert search_result["status"] == "not_found"
    assert search_result["citations"] == []
    assert grade_result["status"] == "no_reference"
    assert grade_result.get("source") is None
    assert "EXAM-ONLY-CONFIDENTIAL" not in json.dumps(grade_result)
    assert course_listing == []
    with pytest.raises(ValueError, match="No indexed course passages"):
        asyncio.run(mcp_server.course_passages("Python"))


@pytest.mark.parametrize("unsafe_course", ["../private", r"..\private", "folder/course"])
def test_passage_resource_rejects_path_like_course_before_storage_access(
    monkeypatch, unsafe_course
):
    from core import vectorstore
    from mcp_server import server as mcp_server

    calls = []

    def unexpected_storage_access(course):
        calls.append(course)
        raise AssertionError("Indexed passage storage must not be queried.")

    monkeypatch.setattr(
        vectorstore,
        "list_course_chunks",
        unexpected_storage_access,
    )

    with pytest.raises(ValueError, match="not a filesystem path"):
        asyncio.run(mcp_server.course_passages(unsafe_course))
    assert calls == []


def test_passage_resource_reports_missing_course_clearly(monkeypatch):
    from core import vectorstore
    from mcp_server import server as mcp_server

    calls = []
    monkeypatch.setattr(
        vectorstore,
        "list_course_chunks",
        lambda course: calls.append(course) or [],
    )

    with pytest.raises(ValueError, match="No indexed course passages"):
        asyncio.run(mcp_server.course_passages("Missing course"))
    assert calls == ["Missing course"]


def test_stdio_server_stdout_contains_only_protocol_messages() -> None:
    async def verify_protocol() -> None:
        env = os.environ.copy()
        env["LLM_PROVIDER"] = "ollama"
        env["STRICT_LOCAL"] = "1"
        env["GROQ_API_KEY"] = " "
        env["GEMINI_API_KEY"] = " "
        env["CEREBRAS_API_KEY"] = " "
        params = StdioServerParameters(
            command=str(PYTHON),
            args=[str(SERVER_FILE)],
            cwd=str(BACKEND_DIR),
            env=env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                response = await session.list_tools()
                assert {tool.name for tool in response.tools} == {
                    "search_course",
                    "generate_quiz",
                    "grade_answer",
                    "get_weak_topics",
                    "create_study_plan",
                }
                assert all(tool.description for tool in response.tools)
                resources = await session.list_resources()
                templates = await session.list_resource_templates()
                assert {resource.name for resource in resources.resources} == {
                    "indexed_courses",
                }
                assert {
                    template.name for template in templates.resourceTemplates
                } == {"course_passages"}
                prompts = await session.list_prompts()
                assert {prompt.name for prompt in prompts.prompts} == {
                    "tutor_explain",
                    "quiz_me",
                    "revision_plan",
                }

    asyncio.run(verify_protocol())


def test_tool_contracts_and_grading_behaviors() -> None:
    async def verify_tools() -> None:
        with NamedTemporaryFile(delete=False) as state_file:
            state_path = Path(state_file.name)
        state_path.unlink()
        progress_ack_path = state_path.with_name(state_path.name + ".ack")
        generation_finished_path = state_path.with_name(
            state_path.name + ".finished"
        )
        env = os.environ.copy()
        env["MCP_TEST_STATE_FILE"] = str(state_path)
        env["MCP_TEST_PROGRESS_ACK_FILE"] = str(progress_ack_path)
        env["MCP_TEST_GENERATION_FINISHED_FILE"] = str(generation_finished_path)
        params = StdioServerParameters(
            command=str(PYTHON),
            args=[str(MOCK_SERVER_FILE)],
            cwd=str(BACKEND_DIR),
            env=env,
        )
        try:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    assert {tool.name for tool in tools.tools} == {
                        "search_course",
                        "generate_quiz",
                        "grade_answer",
                        "get_weak_topics",
                        "create_study_plan",
                    }
                    for tool in tools.tools:
                        assert tool.description
                    quiz_schema = next(
                        tool.inputSchema
                        for tool in tools.tools
                        if tool.name == "generate_quiz"
                    )
                    assert "ctx" not in quiz_schema["properties"]

                    assert _payload(
                        await session.call_tool(
                            "search_course", {"query": ""}
                        )
                    )["error_code"] == "invalid_query"
                    for n in (0, 11):
                        response = _payload(
                            await session.call_tool(
                                "generate_quiz", {"course": "Python", "n": n}
                            )
                        )
                        assert response["status"] == "error"
                        assert response["error_code"] == "invalid_n"
                    large_answer = _payload(
                        await session.call_tool(
                            "grade_answer",
                            {
                                "question_id": None,
                                "student_answer": "x" * 2001,
                            },
                        )
                    )
                    assert large_answer["error_code"] == "answer_too_long"

                    progress_events = []
                    progress_before_core_return = []

                    async def on_progress(progress, total, message):
                        progress_events.append(
                            (progress, total, message, time.perf_counter())
                        )
                        progress_before_core_return.append(
                            not generation_finished_path.exists()
                        )
                        temporary_ack_path = progress_ack_path.with_suffix(
                            ".ack.tmp"
                        )
                        temporary_ack_path.write_text(
                            str(progress), encoding="utf-8"
                        )
                        os.replace(temporary_ack_path, progress_ack_path)

                    call_started = time.perf_counter()
                    generated = _payload(
                        await session.call_tool(
                            "generate_quiz",
                            {"course": "Python", "n": 2},
                            progress_callback=on_progress,
                            meta={"progressToken": "quiz-progress"},
                        )
                    )
                    call_finished = time.perf_counter()
                    assert generated["produced"] == 2
                    assert generated["requested"] == 2
                    assert generated["questions"][0]["question_id"]
                    assert "choices" not in generated["questions"][0]
                    assert generated["questions"][1]["choices"]
                    assert "correct_answer" not in json.dumps(generated)
                    assert "explanation" not in json.dumps(generated)
                    assert [event[0] for event in progress_events] == [1, 2]
                    assert all(progress_before_core_return)
                    assert all(event[3] < call_finished for event in progress_events)
                    assert generation_finished_path.exists()
                    assert call_started < call_finished

                    unknown = _payload(
                        await session.call_tool(
                            "grade_answer",
                            {
                                "question_id": "unknown-question",
                                "student_answer": "Answer.",
                            },
                        )
                    )
                    assert unknown["status"] == "error"
                    assert unknown["error_code"] == "question_not_found"

                    empty = _payload(
                        await session.call_tool(
                            "grade_answer",
                            {
                                "question_id": "question-empty",
                                "student_answer": "",
                            },
                        )
                    )
                    assert empty["status"] == "empty"
                    assert empty["score"] is None
                    assert "expected_answer" not in empty
                    assert "llm_called" not in (
                        state_path.read_text(encoding="utf-8")
                        if state_path.exists()
                        else ""
                    )

                    grading_error = _payload(
                        await session.call_tool(
                            "grade_answer",
                            {
                                "question_id": "question-empty",
                                "student_answer": "A non-empty answer.",
                            },
                        )
                    )
                    assert grading_error["status"] == "error"
                    assert grading_error["score"] is None
                    assert "expected_answer" not in grading_error

                    for student_answer, choice, expected_score in (
                        ("not the right option", "Alpha", 10.0),
                        ("Alpha", "alpha", 0.0),
                    ):
                        graded = _payload(
                            await session.call_tool(
                                "grade_answer",
                                {
                                    "question_id": "question-mcq",
                                    "student_answer": student_answer,
                                    "user_choice": choice,
                                },
                            )
                        )
                        assert graded["status"] == "graded"
                        assert graded["score"] == expected_score

                    no_reference = _payload(
                        await session.call_tool(
                            "grade_answer",
                            {
                                "question_id": None,
                                "question": "No stored reference?",
                                "student_answer": "An answer.",
                            },
                        )
                    )
                    assert no_reference["status"] == "no_reference"
                    assert no_reference["score"] is None

                    core_error = _payload(
                        await session.call_tool(
                            "search_course", {"query": "raise"}
                        )
                    )
                    assert core_error["status"] == "error"
                    assert core_error["error_code"] == "core_error"
                    assert "private core detail" not in json.dumps(core_error)
                    after_error = _payload(
                        await session.call_tool(
                            "search_course", {"query": "normal"}
                        )
                    )
                    assert after_error["status"] == "answered"
        finally:
            state_path.unlink(missing_ok=True)
            progress_ack_path.unlink(missing_ok=True)
            generation_finished_path.unlink(missing_ok=True)

    asyncio.run(verify_tools())


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUN_OLLAMA_MCP_TEST") != "1",
    reason="Set RUN_OLLAMA_MCP_TEST=1 to run the real Ollama MCP check.",
)
def test_slow_real_ollama_search() -> None:
    async def verify_live_stack() -> None:
        params = StdioServerParameters(
            command=str(PYTHON),
            args=[str(SERVER_FILE)],
            cwd=str(BACKEND_DIR),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                response = _payload(
                    await session.call_tool(
                        "search_course",
                        {
                            "query": (
                                "Pourquoi est-il important de ne pas mélanger "
                                "espaces et tabulations lors de l'indentation en Python ?"
                            ),
                            "course": "cours_python",
                        },
                    )
                )
                assert response["status"] in {"answered", "not_found"}

    asyncio.run(verify_live_stack())
