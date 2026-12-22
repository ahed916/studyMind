from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent


class ProviderConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


class GroqConfig(ProviderConfig):
    api_key: str | None = Field(default=None, validation_alias="GROQ_API_KEY")
    model: str = Field(default="llama-3.1-8b-instant", validation_alias="GROQ_MODEL")


class GeminiConfig(ProviderConfig):
    api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    model: str = Field(default="gemini-2.0-flash", validation_alias="GEMINI_MODEL")


class CerebrasConfig(ProviderConfig):
    api_key: str | None = Field(default=None, validation_alias="CEREBRAS_API_KEY")
    model: str = Field(default="llama3.1-8b", validation_alias="CEREBRAS_MODEL")


class OllamaConfig(ProviderConfig):
    base_url: str = Field(
        default="http://localhost:11434",
        validation_alias="OLLAMA_BASE_URL",
    )
    model: str = Field(
        default="qwen3:4b-instruct-2507-q4_K_M",
        validation_alias="OLLAMA_MODEL",
    )
    timeout: float = Field(default=180.0, validation_alias="OLLAMA_TIMEOUT")
    num_ctx: int = Field(
        default=4096,
        ge=512,
        validation_alias="OLLAMA_NUM_CTX",
    )
    num_predict: int = Field(
        default=400,
        ge=1,
        validation_alias="OLLAMA_NUM_PREDICT",
    )
    keep_alive: str = Field(
        default="30m",
        min_length=1,
        validation_alias="OLLAMA_KEEP_ALIVE",
    )


class Settings(BaseSettings):
    mcp_user_id: str | None = Field(default=None, validation_alias="MCP_USER_ID")
    jwt_secret: str = Field(default="", validation_alias="JWT_SECRET")
    auth_env: str = Field(default="", validation_alias="AUTH_ENV")
    cookie_secure: bool | None = Field(default=None, validation_alias="COOKIE_SECURE")
    access_token_minutes: int = Field(default=15, ge=1, validation_alias="ACCESS_TOKEN_MINUTES")
    refresh_token_days: int = Field(default=7, ge=1, validation_alias="REFRESH_TOKEN_DAYS")
    database_path: Path = Field(
        default=BACKEND_DIR / "data" / "app.db",
        validation_alias=AliasChoices("DB_PATH", "DATABASE_PATH"),
    )
    eval_database_path: Path = Field(
        default=BACKEND_DIR / "data" / "eval.db",
        validation_alias="EVAL_DB_PATH",
    )
    collection_name: str = Field(
        default="courses_500_75",
        min_length=1,
        validation_alias="COLLECTION_NAME",
    )
    hybrid_search_enabled: bool = Field(
        default=True,
        validation_alias="HYBRID_SEARCH_ENABLED",
    )
    cors_origins: str = Field(
        default="http://localhost:5173",
        validation_alias="CORS_ORIGINS",
    )
    max_pdf_size_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1,
        validation_alias="MAX_PDF_SIZE_BYTES",
    )
    strict_local: bool = Field(default=True, validation_alias="STRICT_LOCAL")
    llm_provider: Literal["groq", "gemini", "cerebras", "ollama"] = Field(
        default="ollama",
        validation_alias="LLM_PROVIDER",
    )
    retrieval_threshold: float | None = Field(
        default=0.48,
        ge=0.0,
        le=1.0,
        validation_alias="RETRIEVAL_THRESHOLD",
    )
    grading_similarity_threshold: float = Field(
        default=0.56,
        ge=0.0,
        le=1.0,
        validation_alias="GRADING_SIMILARITY_THRESHOLD",
    )
    timeout: float = Field(default=60.0, validation_alias="LLM_TIMEOUT")
    quiz_num_predict: int = Field(
        default=800,
        ge=1,
        validation_alias="QUIZ_NUM_PREDICT",
    )
    quiz_repair_num_predict: int = Field(
        default=256,
        ge=1,
        validation_alias="QUIZ_REPAIR_NUM_PREDICT",
    )
    quiz_temperature: float = Field(
        default=0.3,
        ge=0.0,
        validation_alias="QUIZ_TEMPERATURE",
    )
    quiz_max_attempts_factor: int = Field(
        default=3,
        ge=1,
        validation_alias="QUIZ_MAX_ATTEMPTS_FACTOR",
    )
    quiz_llm_verification: bool = Field(
        default=True,
        validation_alias="QUIZ_LLM_VERIFICATION",
    )
    job_timeout_minutes: float = Field(default=15.0, ge=1.0, validation_alias="JOB_TIMEOUT_MINUTES")
    groq: GroqConfig = Field(default_factory=GroqConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    cerebras: CerebrasConfig = Field(default_factory=CerebrasConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)

    @model_validator(mode="after")
    def enforce_strict_local(self) -> "Settings":
        if not self.strict_local:
            return self
        if self.llm_provider != "ollama":
            raise ValueError(
                f"STRICT_LOCAL=1 interdit le provider distant {self.llm_provider!r}; "
                "utilisez LLM_PROVIDER=ollama ou désactivez explicitement STRICT_LOCAL."
            )
        configured_keys = [
            name
            for name, value in (
                ("GROQ_API_KEY", self.groq.api_key),
                ("GEMINI_API_KEY", self.gemini.api_key),
                ("CEREBRAS_API_KEY", self.cerebras.api_key),
            )
            if value and value.strip()
        ]
        if configured_keys:
            raise ValueError(
                "STRICT_LOCAL=1 interdit les clés API distantes configurées: "
                + ", ".join(configured_keys)
                + ". Supprimez-les de l'environnement."
            )
        return self

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


settings = Settings()
