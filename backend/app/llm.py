from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from .config import Settings


class LLMError(RuntimeError):
    """Base error raised by the LLM client."""


class ConfigurationError(LLMError):
    """Raised when provider configuration is incomplete."""


class AuthenticationError(LLMError):
    """Raised when provider authentication fails."""


class RateLimitError(LLMError):
    """Raised when a provider returns a rate-limit response."""


class TimeoutError(LLMError):
    """Raised when a provider request exceeds the configured timeout."""


class ConnectionError(LLMError):
    """Raised when a provider cannot be reached."""


@dataclass(frozen=True)
class GenerationResult:
    """Generated content and provider metadata when available."""

    content: str
    done_reason: str | None = None
    eval_count: int | None = None

    @property
    def succeeded(self) -> bool:
        """Whether the provider stopped normally rather than truncating output."""
        return self.done_reason != "length"


_REASONING_PREAMBLE = re.compile(
    r"^\s*(?:okay[,!]?\s+let['’]s tackle\b|the user is asking\b|"
    r"first[,!]?\s+i (?:need to|should)\b|let me (?:check|look|think)\b|"
    r"we need to (?:answer|look)\b|analysis\s*:)",
    re.IGNORECASE,
)


class LLMClient:
    def __init__(
        self,
        settings: Settings | None = None,
        provider: str | None = None,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.provider = provider or self.settings.llm_provider
        self.event_callback = event_callback

    def _record_event(self, event: dict[str, Any]) -> None:
        if self.event_callback is not None:
            self.event_callback(event)

    def healthcheck(self) -> bool:
        if self.provider != "ollama":
            return True
        with httpx.Client(timeout=5, trust_env=False) as client:
            return client.get(self.settings.ollama.base_url.rstrip("/") + "/api/tags").is_success

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful assistant.",
        temperature: float = 0.2,
    ) -> str:
        return self.generate_with_metadata(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
        ).content

    def generate_with_metadata(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful assistant.",
        temperature: float = 0.2,
        *,
        num_predict: int | None = None,
        json_mode: bool = False,
    ) -> GenerationResult:
        """Generate content while exposing completion metadata for quiz calls."""
        if not prompt.strip():
            raise ConfigurationError("Prompt cannot be empty.")
        if json_mode:
            prompt = (
                "Return only one valid JSON object. Do not include markdown "
                "fences or text outside the JSON.\n\n" + prompt
            )

        try:
            if self.provider == "groq":
                content = self._generate_groq(prompt, system_prompt, temperature)
            elif self.provider == "gemini":
                content = self._generate_gemini(prompt, system_prompt, temperature)
            elif self.provider == "cerebras":
                content = self._generate_cerebras(prompt, system_prompt, temperature)
            elif self.provider == "ollama":
                return self._generate_ollama(
                    prompt,
                    system_prompt,
                    temperature,
                    num_predict=num_predict,
                    json_mode=json_mode,
                )
            else:
                raise ConfigurationError(
                    f"Unsupported LLM provider: {self.provider}. "
                    "Choose groq, gemini, cerebras, or ollama."
                )
            return GenerationResult(content=content)
        except (TimeoutError, ConnectionError, RateLimitError,
                AuthenticationError, ConfigurationError):
            raise
        except httpx.TimeoutException as exc:
            timeout = (
                self.settings.ollama.timeout
                if self.provider == "ollama"
                else self.settings.timeout
            )
            raise TimeoutError(
                f"{self.provider} request timed out after "
                f"{timeout} seconds."
            ) from exc
        except httpx.HTTPStatusError as exc:
            self._raise_http_status(exc)
        except httpx.RequestError as exc:
            raise ConnectionError(
                f"Could not connect to {self.provider}: {exc}"
            ) from exc
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            code = getattr(exc, "status", None)
            message = str(exc)
            if status == 429 or code == 429:
                raise RateLimitError(
                    f"{self.provider} rate limit exceeded. Retry later."
                ) from exc
            if status in (401, 403) or code in (401, 403):
                raise AuthenticationError(
                    f"{self.provider} authentication failed."
                ) from exc
            raise LLMError(f"{self.provider} generation failed: {message}") from exc

    def _generate_groq(
        self, prompt: str, system_prompt: str, temperature: float
    ) -> str:
        if not self.settings.groq.api_key:
            raise ConfigurationError(
                "GROQ_API_KEY is missing. Configure it in backend/.env."
            )
        from groq import Groq

        client = Groq(api_key=self.settings.groq.api_key)
        response = client.chat.completions.create(
            model=self.settings.groq.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            timeout=self.settings.timeout,
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMError("Groq returned an empty response.")
        return content.strip()

    def _generate_gemini(
        self, prompt: str, system_prompt: str, temperature: float
    ) -> str:
        if not self.settings.gemini.api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is missing. Configure it in backend/.env."
            )
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini.api_key)
        response = client.models.generate_content(
            model=self.settings.gemini.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                http_options=types.HttpOptions(
                    timeout=int(self.settings.timeout * 1000)
                ),
            ),
        )
        content = getattr(response, "text", None)
        if not content:
            raise LLMError("Gemini returned an empty response.")
        return content.strip()

    def _generate_cerebras(
        self, prompt: str, system_prompt: str, temperature: float
    ) -> str:
        if not self.settings.cerebras.api_key:
            raise ConfigurationError(
                "CEREBRAS_API_KEY is missing. Configure it in backend/.env."
            )
        from cerebras.cloud.sdk import Cerebras

        client = Cerebras(api_key=self.settings.cerebras.api_key)
        response = client.chat.completions.create(
            model=self.settings.cerebras.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            timeout=self.settings.timeout,
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMError("Cerebras returned an empty response.")
        return content.strip()

    def _generate_ollama(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float,
        *,
        num_predict: int | None = None,
        json_mode: bool = False,
    ) -> GenerationResult:
        base_url = self.settings.ollama.base_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        url = base_url + "/api/chat"
        for attempt in (1, 2):
            try:
                with httpx.Client(timeout=self.settings.ollama.timeout) as client:
                    payload: dict[str, Any] = {
                        "model": self.settings.ollama.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        "stream": False,
                        "think": False,
                        "keep_alive": self.settings.ollama.keep_alive,
                        "options": {
                            "temperature": temperature,
                            "num_ctx": self.settings.ollama.num_ctx,
                            "num_predict": (
                                num_predict
                                if num_predict is not None
                                else self.settings.ollama.num_predict
                            ),
                        },
                    }
                    if json_mode:
                        payload["format"] = "json"
                    response = client.post(
                        url,
                        json=payload,
                    )
                    if (
                        json_mode
                        and response.status_code == 400
                        and "format" in response.text.lower()
                    ):
                        payload.pop("format")
                        response = client.post(url, json=payload)
                    response.raise_for_status()
                    response_body = response.json()
                    message = response_body.get("message", {})
                    content = message.get("content")
                    if isinstance(content, str):
                        content = re.sub(
                            r"<think>.*?(?:</think>|$)",
                            "",
                            content,
                            flags=re.IGNORECASE | re.DOTALL,
                        )
                        content = content.strip()
                self._record_event({
                    "type": "http_success",
                    "attempt": attempt,
                    "status_code": response.status_code,
                    "done_reason": response_body.get("done_reason"),
                    "eval_count": response_body.get("eval_count"),
                    "raw_model_output": message.get("content"),
                })
                if not content:
                    raise LLMError("Ollama returned an empty response.")
                if _REASONING_PREAMBLE.match(content):
                    self._record_event({
                        "type": "reasoning_leak_blocked",
                        "attempt": attempt,
                    })
                    raise LLMError(
                        "Ollama response begins with a reasoning-style preamble; "
                        "it was blocked before answer and citation processing."
                    )
                return GenerationResult(
                    content=content,
                    done_reason=response_body.get("done_reason"),
                    eval_count=response_body.get("eval_count"),
                )
            except httpx.TimeoutException as exc:
                retrying = attempt == 1
                self._record_event({
                    "type": "timeout",
                    "attempt": attempt,
                    "timeout_seconds": self.settings.ollama.timeout,
                    "retrying": retrying,
                    "message": str(exc),
                })
                if not retrying:
                    raise
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                if status_code < 500:
                    raise
                retrying = attempt == 1
                self._record_event({
                    "type": "http_5xx",
                    "attempt": attempt,
                    "status_code": status_code,
                    "retrying": retrying,
                    "message": exc.response.text[:300],
                })
                if not retrying:
                    raise
        raise LLMError("Ollama request exhausted its retry attempts.")

    def _raise_http_status(self, exc: httpx.HTTPStatusError) -> None:
        status = exc.response.status_code
        if status == 429:
            raise RateLimitError(
                f"{self.provider} rate limit exceeded. Retry later."
            ) from exc
        if status in (401, 403):
            raise AuthenticationError(
                f"{self.provider} authentication failed."
            ) from exc
        raise LLMError(
            f"{self.provider} returned HTTP {status}: "
            f"{exc.response.text[:300]}"
        ) from exc
