from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from src.agents.orchestrator import MultiAgentOrchestrator
from src.api.app import app
from src.mcp.server import MCPServer
from src.memory.graph_store import GraphMemoryStore


@pytest.mark.asyncio
async def test_multi_agent_dag_orchestrator_end_to_end() -> None:
    store = GraphMemoryStore(None)
    server = MCPServer(workspace_root=Path("."), memory_store=store)
    orch = MultiAgentOrchestrator(mcp_server=server, max_concurrency=4)
    try:
        report = await orch.run(
            "Analyze MCPServer protocol handlers and GraphMemoryStore multi-hop recall",
            parallel=True,
        )
        assert report.dag_waves == 2
        assert report.findings
        assert report.evidence_coverage >= 0.75
        assert report.memory_triples_added >= 1
        assert store.stats()["triples"] >= 1
        assert store.stats()["episodes"] == 1
    finally:
        store.close()


def test_fastapi_mcp_and_research_endpoints() -> None:
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        rpc = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": "req-1", "method": "tools/list", "params": {}},
        )
        assert rpc.status_code == 200
        assert len(rpc.json()["result"]["tools"]) == 6

        res = client.post(
            "/v1/research",
            json={
                "goal": "Map MultiAgentOrchestrator DAG execution and verify architecture",
                "parallel": True,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["dag_waves"] == 2
        assert body["evidence_coverage"] >= 0.75

        m = client.get("/v1/memory/stats")
        assert m.status_code == 200
        assert m.json()["triples"] >= 1
