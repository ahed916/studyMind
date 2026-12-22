from unittest.mock import Mock, patch

import httpx
import pytest

from app.config import OllamaConfig, Settings
from app.llm import (
    AuthenticationError,
    ConfigurationError,
    ConnectionError,
    LLMClient,
    LLMError,
    RateLimitError,
    TimeoutError,
)
from core.prompts import RAG_SYSTEM_PROMPT


def test_configuration_reads_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    settings = Settings()
    assert settings.llm_provider == "ollama"
    assert settings.ollama.model == "qwen3:4b"

def test_default_provider_is_ollama_and_strict_local_is_enabled(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("STRICT_LOCAL", raising=False)
    assert Settings(_env_file=None).llm_provider == "ollama"
    assert Settings(_env_file=None).strict_local is True


def test_hybrid_search_is_enabled_by_default(monkeypatch):
    monkeypatch.delenv("HYBRID_SEARCH_ENABLED", raising=False)
    assert Settings(_env_file=None).hybrid_search_enabled is True


def test_strict_local_rejects_remote_provider_clearly(monkeypatch):
    from pydantic import ValidationError

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("STRICT_LOCAL", "1")
    with pytest.raises(ValidationError, match="STRICT_LOCAL=1 interdit le provider distant"):
        Settings(_env_file=None)


def test_strict_local_rejects_remote_api_keys(monkeypatch):
    from pydantic import ValidationError

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="STRICT_LOCAL=1 interdit les clés API"):
        Settings(
            _env_file=None,
            llm_provider="ollama",
            strict_local=True,
            groq={"api_key": "test-key"},
        )


def test_collection_name_is_configurable_and_defaults_to_controlled_index(monkeypatch):
    monkeypatch.delenv("COLLECTION_NAME", raising=False)
    assert Settings(_env_file=None).collection_name == "courses_500_75"
    monkeypatch.setenv("COLLECTION_NAME", "courses_500_75")
    assert Settings(_env_file=None).collection_name == "courses_500_75"


def test_retrieval_threshold_defaults_to_point_48(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_THRESHOLD", raising=False)
    assert Settings(_env_file=None).retrieval_threshold == 0.48


def test_quiz_llm_verification_is_enabled_by_default(monkeypatch):
    monkeypatch.delenv("QUIZ_LLM_VERIFICATION", raising=False)
    assert Settings(_env_file=None).quiz_llm_verification is True


def test_ollama_model_defaults_to_instruct_2507(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert Settings(_env_file=None).ollama.model == "qwen3:4b-instruct-2507-q4_K_M"


def test_ollama_context_window_is_configurable(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    settings = Settings(llm_provider="ollama")
    assert settings.ollama.num_ctx == 4096


def test_ollama_timeout_defaults_to_180_seconds():
    assert OllamaConfig(_env_file=None).timeout == 180.0


def test_ollama_native_payload_disables_thinking_limits_output_and_keeps_model_loaded():
    settings = Settings(
        llm_provider="ollama",
        ollama={
            "base_url": "http://localhost:11434",
            "model": "qwen3:4b",
            "num_ctx": 4096,
            "num_predict": 400,
            "keep_alive": "30m",
        },
    )
    response = httpx.Response(
        200,
        json={"message": {"content": "Réponse concise"}},
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )

    with patch("httpx.Client") as client_cls:
        client = client_cls.return_value.__enter__.return_value
        client.post.return_value = response
        assert LLMClient(settings).generate("Question") == "Réponse concise"

    payload = client.post.call_args.kwargs["json"]
    assert payload["think"] is False
    assert payload["keep_alive"] == "30m"
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 400
    assert payload["messages"] == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Question"},
    ]


def test_quiz_generation_uses_per_call_limits_and_json_mode():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )
    response = httpx.Response(
        200,
        json={
            "message": {"content": '{"type":"short"}'},
            "done_reason": "stop",
            "eval_count": 54,
        },
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )

    with patch("httpx.Client") as client_cls:
        client = client_cls.return_value.__enter__.return_value
        client.post.return_value = response
        result = LLMClient(settings).generate_with_metadata(
            "Question",
            temperature=0.3,
            num_predict=800,
            json_mode=True,
        )

    payload = client.post.call_args.kwargs["json"]
    assert payload["format"] == "json"
    assert payload["options"]["num_predict"] == 800
    assert "only one valid JSON object" in payload["messages"][1]["content"]
    assert result.content == '{"type":"short"}'
    assert result.done_reason == "stop"
    assert result.eval_count == 54
    assert result.succeeded is True


def test_length_done_reason_marks_generation_as_failed():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )
    response = httpx.Response(
        200,
        json={
            "message": {"content": '{"type":"mcq"'},
            "done_reason": "length",
            "eval_count": 800,
        },
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.return_value = response
        result = LLMClient(settings).generate_with_metadata(
            "Question", json_mode=True
        )

    assert result.done_reason == "length"
    assert result.succeeded is False


def test_rag_prompt_limits_length_and_preserves_exact_refusal_instruction():
    assert "return exactly: INFO_NOT_FOUND" in RAG_SYSTEM_PROMPT
    assert "at most five sentences" in RAG_SYSTEM_PROMPT
    assert "Put a [n] citation after every factual claim" in RAG_SYSTEM_PROMPT


def test_ollama_strips_think_block_and_never_returns_mocked_reasoning():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )
    response = httpx.Response(
        200,
        json={
            "message": {
                "thinking": "separate internal reasoning",
                "content": "<think>reasoning in content</think>Réponse complète [1].",
            },
            "done_reason": "stop",
        },
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.return_value = response
        result = LLMClient(settings).generate("Question")

    assert result == "Réponse complète [1]."
    assert not result.startswith("reasoning")


def test_ollama_blocks_untagged_reasoning_preamble():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )
    response = httpx.Response(
        200,
        json={
            "message": {
                "content": "Okay, let's tackle this question. The answer is [1].",
            },
            "done_reason": "stop",
            "eval_count": 24,
        },
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )
    events = []

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.return_value = response
        with pytest.raises(LLMError, match="reasoning-style preamble"):
            LLMClient(settings, event_callback=events.append).generate("Question")

    assert events[-1] == {
        "type": "reasoning_leak_blocked",
        "attempt": 1,
    }


def test_provider_selection(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "cerebras")
    settings = Settings(strict_local=False)
    assert LLMClient(settings).provider == "cerebras"
    assert LLMClient(settings, provider="gemini").provider == "gemini"


def test_missing_groq_key():
    settings = Settings(
        llm_provider="groq",
        strict_local=False,
        groq={"api_key": None, "model": "test-model"},
    )
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        LLMClient(settings).generate("Bonjour")


def test_successful_ollama_mock():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )
    response = httpx.Response(
        200,
        json={"message": {"content": "Bonjour depuis Ollama"}},
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.return_value = response
        assert LLMClient(settings).generate("Bonjour") == "Bonjour depuis Ollama"


def test_ollama_base_url_with_v1_uses_native_chat_route(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    settings = Settings(llm_provider="ollama")
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    response = httpx.Response(
        200,
        json={"message": {"content": "Bonjour depuis Ollama"}},
        request=request,
    )

    with patch("httpx.Client") as client_cls:
        client = client_cls.return_value.__enter__.return_value
        client.post.return_value = response
        assert LLMClient(settings).generate("Bonjour") == "Bonjour depuis Ollama"
        client.post.assert_called_once()
        assert client.post.call_args.args[0] == "http://localhost:11434/api/chat"


def test_ollama_connection_error():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.side_effect = (
            httpx.ConnectError("offline")
        )
        with pytest.raises(ConnectionError, match="Could not connect"):
            LLMClient(settings).generate("Bonjour")


def test_ollama_timeout_error(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT", "75")
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.side_effect = [
            httpx.TimeoutException("too slow"),
            httpx.TimeoutException("still too slow"),
        ]
        with pytest.raises(TimeoutError, match="timed out after 75.0 seconds"):
            LLMClient(settings).generate("Bonjour")
        assert client_cls.call_count == 2
        assert all(
            call.kwargs == {"timeout": 75.0}
            for call in client_cls.call_args_list
        )
        assert client_cls.return_value.__enter__.return_value.post.call_count == 2


def test_ollama_retries_timeout_once_and_records_attempts():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )
    response = httpx.Response(
        200,
        json={
            "message": {"content": "Réponse"},
            "done_reason": "stop",
            "eval_count": 12,
        },
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )
    events = []

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.side_effect = [
            httpx.TimeoutException("slow"),
            response,
        ]
        result = LLMClient(settings, event_callback=events.append).generate("Bonjour")

    assert result == "Réponse"
    assert events[0]["type"] == "timeout"
    assert events[0]["retrying"] is True
    assert events[1] == {
        "type": "http_success",
        "attempt": 2,
        "status_code": 200,
        "done_reason": "stop",
        "eval_count": 12,
        "raw_model_output": "Réponse",
    }


def test_ollama_retries_http_5xx_once_and_logs_it():
    settings = Settings(
        llm_provider="ollama",
        ollama={"base_url": "http://localhost:11434", "model": "qwen3:4b"},
    )
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    response_500 = httpx.Response(500, text="server error", request=request)
    response_ok = httpx.Response(
        200,
        json={"message": {"content": "Réponse"}},
        request=request,
    )
    events = []

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.side_effect = [
            response_500,
            response_ok,
        ]
        result = LLMClient(settings, event_callback=events.append).generate("Bonjour")

    assert result == "Réponse"
    assert events[0]["type"] == "http_5xx"
    assert events[0]["status_code"] == 500
    assert events[0]["retrying"] is True
    assert events[1]["type"] == "http_success"


def test_http_rate_limit_error():
    settings = Settings(llm_provider="ollama")
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    response = httpx.Response(429, text="limit", request=request)
    exc = httpx.HTTPStatusError("429", request=request, response=response)

    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.side_effect = exc
        with pytest.raises(RateLimitError, match="rate limit"):
            LLMClient(settings).generate("Bonjour")


def test_mocked_groq_success():
    settings = Settings(
        llm_provider="groq",
        strict_local=False,
        groq={"api_key": "test-key", "model": "test-model"},
    )
    mock_choice = Mock()
    mock_choice.message.content = "Réponse Groq"
    mock_response = Mock()
    mock_response.choices = [mock_choice]

    with patch("groq.Groq") as groq_cls:
        groq_cls.return_value.chat.completions.create.return_value = mock_response
        assert LLMClient(settings).generate("Bonjour") == "Réponse Groq"
