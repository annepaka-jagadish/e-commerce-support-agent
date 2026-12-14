"""Runtime configuration. Loaded from environment / .env, validated once at import."""

from datetime import datetime
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Databases ---
    ecom_db_url: str
    agent_db_url: str

    # --- Auth ---
    jwt_secret: SecretStr
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # --- Runtime ---
    app_env: str = "local"
    log_level: str = "INFO"

    simulated_now: datetime = datetime.fromisoformat("2026-12-01T12:00:00+05:30")

    # Per-call timeout for read-risk tools.
    tool_timeout_read_seconds: float = 5.0
    # Qdrant / LLM / tracing fields land with the slices that need them.

    # --- LLM provider (OpenAI-compatible router) ---
    llm_base_url: str = "https://api.airouter.in/v1"
    llm_api_key: SecretStr = SecretStr("")  # empty by default so CI/tests can load settings
    llm_model: str = "openai/gpt-4.1-nano"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=600, ge=1)
    llm_timeout_seconds: float = Field(default=20.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # --- Agent loop limits (per turn) ---
    history_window_turns: int = Field(default=6, ge=1)
    agent_max_steps: int = Field(default=6, ge=1)
    agent_max_tool_calls: int = Field(default=5, ge=1)
    agent_max_repeated_calls: int = Field(default=3, ge=2)
    agent_max_tool_failures: int = Field(default=2, ge=1)
    agent_max_invalid_actions: int = Field(default=2, ge=1)
    agent_token_budget: int = Field(default=20_000, ge=1)
    agent_turn_timeout_seconds: float = Field(default=45.0, gt=0)
    agent_stale_turn_margin_seconds: float = Field(default=30.0, ge=0)

    embed_model_id: str = "voyage/voyage-4"
    embed_dim: int = 1024
    qdrant_url: str = "http://localhost:6333"
    cors_origins: str = ""  # comma-separated: "http://localhost:5173,https://app.example.com"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # populated from env, not constructor args
