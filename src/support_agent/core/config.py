"""Runtime configuration. Loaded from environment / .env, validated once at import."""

from functools import lru_cache

from pydantic import SecretStr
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

    # Qdrant / LLM / tracing fields land with the slices that need them.


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # populated from env, not constructor args
