from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MCP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    server_name: str = "mcp-multi-agent-researcher"
    server_version: str = "1.0.0"
    workspace_root: Path = Path(".")
    memory_db_path: Path = Path("data/graph_memory.sqlite3")

    max_concurrency: int = 4
    tool_timeout_seconds: float = 10.0
    max_tool_calls_per_run: int = 24

    # Optional external LLM for report synthesis
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"


settings = Settings()
