from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agents.orchestrator import MultiAgentOrchestrator, ResearchReport
from src.config import settings
from src.mcp.server import MCPServer
from src.memory.graph_store import GraphMemoryStore


class ResearchRequest(BaseModel):
    goal: str = Field(min_length=3, max_length=1500)
    parallel: bool = True


class RuntimeState:
    def __init__(self) -> None:
        self.memory: GraphMemoryStore | None = None
        self.mcp: MCPServer | None = None
        self.orchestrator: MultiAgentOrchestrator | None = None


runtime = RuntimeState()


def _ensure_initialized() -> tuple[GraphMemoryStore, MCPServer, MultiAgentOrchestrator]:
    if runtime.mcp is None or runtime.orchestrator is None or runtime.memory is None:
        runtime.memory = GraphMemoryStore(settings.memory_db_path)
        runtime.mcp = MCPServer(
            workspace_root=settings.workspace_root,
            memory_store=runtime.memory,
            name=settings.server_name,
            version=settings.server_version,
        )
        runtime.orchestrator = MultiAgentOrchestrator(
            mcp_server=runtime.mcp,
            max_concurrency=settings.max_concurrency,
            tool_timeout_seconds=settings.tool_timeout_seconds,
            max_tool_calls=settings.max_tool_calls_per_run,
            openai_api_key=settings.openai_api_key,
            openai_base_url=settings.openai_base_url,
            llm_model=settings.llm_model,
        )
    return runtime.memory, runtime.mcp, runtime.orchestrator


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    _ensure_initialized()
    yield
    if runtime.memory is not None:
        runtime.memory.close()
        runtime.memory = None
        runtime.mcp = None
        runtime.orchestrator = None


app = FastAPI(
    title="MCP Multi-Agent Codebase & Research Assistant",
    version=settings.server_version,
    description=(
        "Model Context Protocol (JSON-RPC 2.0) server + DAG Multi-Agent Orchestrator "
        "with persistent SQLite Knowledge Graph memory and Critic claim verification."
    ),
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    memory, mcp, _ = _ensure_initialized()
    return {
        "status": "ok",
        "server": mcp.name,
        "protocol_version": mcp.PROTOCOL_VERSION,
        "workspace_root": str(mcp.workspace_root),
        "memory_stats": memory.stats(),
    }


@app.post("/mcp")
async def mcp_rpc(payload: dict[str, Any]) -> dict[str, Any]:
    """Streamable HTTP JSON-RPC 2.0 endpoint for Model Context Protocol clients."""
    _, mcp, _ = _ensure_initialized()
    resp = await mcp.handle_request(payload)
    return resp.model_dump(exclude_none=True)


@app.post("/v1/research", response_model=ResearchReport)
async def run_research(req: ResearchRequest) -> ResearchReport:
    _, _, orchestrator = _ensure_initialized()
    return await orchestrator.run(goal=req.goal, parallel=req.parallel)


@app.get("/v1/memory/stats")
async def memory_stats() -> dict[str, int]:
    memory, _, _ = _ensure_initialized()
    return memory.stats()
