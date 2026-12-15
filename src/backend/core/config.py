"""Central application configuration.

All tunable values live here instead of being scattered across modules.
Values are read from environment variables or the ``config/.env`` file
(``pydantic-settings``), so a deployment only needs to set environment
variables / ``config/.env`` to change behaviour.
"""

from __future__ import annotations

from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from the environment / ``config/.env``."""

    model_config = SettingsConfigDict(
        env_file="config/.env",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False

    # Database
    database_url: str = "feedback.db"

    # Auth (lecturer dashboard)
    admin_username: str = "admin"
    admin_password_hash: str = ""
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 120

    # LLM gateway (LiteLLM proxy, OpenAI-compatible)
    litellm_api_key: str = ""
    litellm_base_url: str = ""
    llm_model_name: str = "openai/gpt-6-luna"
    llm_reasoning_effort: str | None = "none"

    # Embedding model (OpenAI-compatible, via LiteLLM proxy)
    embedding_model: str = "openai/text-embedding-3-large"
    embedding_dimension: int = 3072
    embedding_batch_size: int = 64

    # Clustering
    # HAC complete linkage calibrated for text-embedding-3-large
    # Greedy remains available as a rollback with cluster_similarity_threshold=0.345
    cluster_algorithm: Literal["greedy", "hac"] = "hac"
    cluster_similarity_threshold: float = 0.275
    cluster_weight_msg: float = 1.0
    cluster_weight_vote: float = 2.0

    # Batch scheduler
    scheduler_poll_interval_seconds: float = 0.5
    llm_timeout_seconds: int = 15
    max_retry_count: int = 3
    summary_cache_cap: int = 128

    # SSE broadcast
    sse_broadcast_queue_maxsize: int = 1024

    # Sessions
    session_id_length: int = 6

    @field_validator("admin_password_hash")
    @classmethod
    def _validate_admin_password_hash(cls, value: str) -> str:
        if not value:
            raise RuntimeError(
                "ADMIN_PASSWORD_HASH must be set in the environment"
            )
        if not value.startswith(("$2a$", "$2b$", "$2y$")):
            raise RuntimeError(
                "ADMIN_PASSWORD_HASH must be a bcrypt hash (start with $2a$/$2b$/$2y$)"
            )
        return value

    @field_validator("jwt_secret_key")
    @classmethod
    def _validate_jwt_secret_key(cls, value: str) -> str:
        if not value:
            raise RuntimeError(
                "JWT_SECRET_KEY must be set in the environment"
            )
        return value


settings = Settings()