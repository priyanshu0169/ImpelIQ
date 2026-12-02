"""
Environment settings: infrastructure and secrets.

There are two kinds of configuration in this project, and they never mix:

  * **Environment variables** (this file) - API keys, URLs, ports, limits.
    Things that change between *deployments* and things that must stay secret.
  * **The site profile** (`config/site-profile.json`, see `site_profile.py`) - the
    assistant's name, prompts, branding, retrieval tuning, what to crawl.
    Things that describe *the website being served*. Never secret.

Variable names match the original Node.js project wherever the meaning is the same,
so an existing `.env` can be copied across with very few edits.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The project root: the folder that holds pyproject.toml.
# settings.py lives in src/shopsage/, so the root is three levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Every environment variable the application reads, with defaults and validation."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # the old .env has Node-only variables; ignore them quietly
        case_sensitive=False,
    )

    # --- Runtime -------------------------------------------------------------
    app_env: Literal["development", "production", "test"] = Field(
        default="development", alias="APP_ENV"
    )
    service_name: str = Field(default="shopsage-backend", alias="SERVICE_NAME")
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=3100, alias="PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: Literal["pretty", "json"] = Field(default="pretty", alias="LOG_FORMAT")
    site_profile_path: Path = Field(
        default=PROJECT_ROOT / "config" / "site-profile.json", alias="SITE_PROFILE_PATH"
    )

    # --- HTTP ----------------------------------------------------------------
    cors_allowed_origins: str = Field(default="*", alias="CORS_ALLOWED_ORIGINS")
    trust_proxy: bool = Field(default=False, alias="TRUST_PROXY")

    # --- LLM gateway (any OpenAI-compatible endpoint) -------------------------
    llm_api_key: SecretStr = Field(default=SecretStr(""), alias="LLM_API_KEY")
    llm_base_url: str = Field(default="", alias="LLM_BASE_URL")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1024, alias="LLM_MAX_TOKENS")
    llm_timeout_ms: int = Field(default=60_000, alias="LLM_TIMEOUT_MS")
    llm_max_attempts: int = Field(default=3, alias="LLM_MAX_ATTEMPTS")

    # A second, usually cheaper model for the "helper" calls of the pipeline:
    # query planning, reranking, chunk enrichment, compression. Empty = LLM_MODEL.
    utility_llm_model: str = Field(default="", alias="UTILITY_LLM_MODEL")
    # The model that grades answers during evaluation (LLM-as-a-judge).
    # Empty = LLM_MODEL. A stronger judge than the answering model is better practice.
    judge_llm_model: str = Field(default="", alias="JUDGE_LLM_MODEL")

    # How LangChain asks the model for structured (Pydantic) output.
    #   json_schema       - OpenAI "structured outputs"; strictest, best on OpenAI models
    #   function_calling  - works on almost every OpenAI-compatible gateway
    #   json_mode         - oldest fallback
    structured_output_method: Literal["json_schema", "function_calling", "json_mode"] = Field(
        default="function_calling", alias="STRUCTURED_OUTPUT_METHOD"
    )

    # --- Embeddings ------------------------------------------------------------
    # Empty base URL / key fall back to the LLM gateway's - most gateways serve both.
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_api_key: SecretStr = Field(default=SecretStr(""), alias="EMBEDDING_API_KEY")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_dimensions: int = Field(default=1536, alias="EMBEDDING_DIMENSIONS")
    embedding_batch_size: int = Field(default=16, alias="EMBEDDING_BATCH_SIZE")
    embedding_timeout_ms: int = Field(default=30_000, alias="EMBEDDING_TIMEOUT_MS")

    # --- Vector database (Qdrant) ---------------------------------------------
    # Leave QDRANT_URL empty to run Qdrant *embedded* - it stores everything in
    # QDRANT_PATH on disk, inside this Python process. No Docker, no server.
    # Set QDRANT_URL (e.g. a qdrant.exe binary or Qdrant Cloud) for multiple processes.
    qdrant_url: str = Field(default="", alias="QDRANT_URL")
    qdrant_path: Path = Field(default=PROJECT_ROOT / "data" / "qdrant", alias="QDRANT_PATH")
    qdrant_api_key: SecretStr = Field(default=SecretStr(""), alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(default="shopsage_knowledge", alias="QDRANT_COLLECTION")
    qdrant_timeout_ms: int = Field(default=10_000, alias="QDRANT_TIMEOUT_MS")

    # --- Crawl snapshots ---------------------------------------------------------
    # Every crawl is saved here as readable markdown + a manifest (see
    # ingestion/snapshots.py), so the vector database can be rebuilt without
    # re-crawling. SNAPSHOT_KEEP = how many to keep per site (0 = keep all).
    snapshot_path: Path = Field(default=PROJECT_ROOT / "data" / "snapshots", alias="SNAPSHOT_PATH")
    snapshot_keep: int = Field(default=10, ge=0, alias="SNAPSHOT_KEEP")

    # --- Conversation history --------------------------------------------------
    #   memory - in-process; fine for development and a single instance
    #   sqlite - a file on disk; survives restarts, single host
    #   redis  - shared between several instances (pip install shopsage[redis])
    conversation_store: Literal["memory", "sqlite", "redis"] = Field(
        default="sqlite", alias="CONVERSATION_STORE"
    )
    sqlite_path: Path = Field(
        default=PROJECT_ROOT / "data" / "conversations.sqlite3", alias="SQLITE_PATH"
    )
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    redis_key_prefix: str = Field(default="shopsage:conv", alias="REDIS_KEY_PREFIX")

    # --- Rate limiting and capacity ----------------------------------------------
    rate_limit_enabled: bool = Field(default=True, alias="RATE_LIMIT_ENABLED")
    rate_limit_window_ms: int = Field(default=60_000, alias="RATE_LIMIT_WINDOW_MS")
    rate_limit_max_requests: int = Field(default=30, alias="RATE_LIMIT_MAX_REQUESTS")
    max_concurrent_streams_per_client: int = Field(
        default=2, alias="MAX_CONCURRENT_STREAMS_PER_CLIENT"
    )
    max_concurrent_streams: int = Field(default=50, alias="MAX_CONCURRENT_STREAMS")

    # --- Metrics (Prometheus) ---------------------------------------------------------
    metrics_enabled: bool = Field(default=False, alias="METRICS_ENABLED")
    metrics_token: SecretStr = Field(default=SecretStr(""), alias="METRICS_TOKEN")

    # --- Admin UI (chat playground, evaluation dashboard, vector explorer) ------------
    admin_enabled: bool = Field(default=True, alias="ADMIN_ENABLED")
    admin_username: str = Field(default="admin", alias="ADMIN_USERNAME")
    admin_password: SecretStr = Field(default=SecretStr(""), alias="ADMIN_PASSWORD")

    # --- Retrieval tracing (admin playground and evaluation runs only) ----------------
    # The public chat API never records traces. Playground traces stay in memory; traces
    # of evaluation runs are saved next to (not inside) the run files.
    retrieval_trace_enabled: bool = Field(default=True, alias="RETRIEVAL_TRACE_ENABLED")
    # Re-run each search's dense and sparse legs separately after the turn (read-only
    # Qdrant queries, no embedding calls) so the trace can show both channels.
    retrieval_trace_channels: bool = Field(default=True, alias="RETRIEVAL_TRACE_CHANNELS")
    retrieval_trace_dir: Path = Field(
        default=PROJECT_ROOT / "evaluation" / "traces", alias="RETRIEVAL_TRACE_DIR"
    )
    retrieval_trace_snippet_chars: int = Field(
        default=160, ge=0, le=1000, alias="RETRIEVAL_TRACE_SNIPPET_CHARS"
    )

    # ------------------------------------------------------------------------------------
    @field_validator(
        "site_profile_path",
        "qdrant_path",
        "sqlite_path",
        "snapshot_path",
        "retrieval_trace_dir",
        mode="after",
    )
    @classmethod
    def _relative_to_project(cls, path: Path) -> Path:
        """'./data/qdrant' means <project>/data/qdrant, whatever folder you run from."""
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @model_validator(mode="after")
    def _check_production_rules(self) -> Settings:
        """Refuse dangerous combinations at boot, not on a customer's first request."""
        if self.metrics_enabled and len(self.metrics_token.get_secret_value()) < 16:
            raise ValueError(
                "METRICS_ENABLED=true requires METRICS_TOKEN of at least 16 characters"
            )
        if (
            self.app_env == "production"
            and self.admin_enabled
            and not self.admin_password.get_secret_value()
        ):
            raise ValueError(
                "In production the admin UI needs ADMIN_PASSWORD (or set ADMIN_ENABLED=false)"
            )
        return self

    # --- Convenience helpers --------------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def utility_model(self) -> str:
        return self.utility_llm_model or self.llm_model

    @property
    def judge_model(self) -> str:
        return self.judge_llm_model or self.llm_model

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key.get_secret_value() or self.llm_api_key.get_secret_value()

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]

    def missing_llm_settings(self) -> list[str]:
        """Names of the variables an assistant cannot work without."""
        missing = []
        if not self.llm_api_key.get_secret_value():
            missing.append("LLM_API_KEY")
        if not self.llm_model:
            missing.append("LLM_MODEL")
        return missing


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process (reading .env is not free, and must be consistent)."""
    return Settings()
