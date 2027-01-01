from __future__ import annotations

from pathlib import Path
import pytest

from src.mcp.server import MCPServer
from src.memory.graph_store import GraphMemoryStore, Triple


def test_graph_memory_persistence_and_multihop_recall(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.sqlite3"
    store = GraphMemoryStore(db_path)
    store.upsert_triple(Triple(subject="FastAPI", relation="exposes", object="MCP Endpoint"))
    store.upsert_triple(Triple(subject="MCP Endpoint", relation="speaks", object="JSON-RPC 2.0"))
    store.add_episode("s1", "Verified FastAPI JSON-RPC MCP transport", tags=["mcp", "fastapi"])
    store.close()

    reloaded = GraphMemoryStore(db_path)
    try:
        res = reloaded.recall("FastAPI protocol", max_hops=2, limit=10)
        objects = {f["object"] for f in res["facts"]}
        assert "MCP Endpoint" in objects
        assert "JSON-RPC 2.0" in objects
        assert res["episodes"]
        assert reloaded.stats()["triples"] == 2
    finally:
        reloaded.close()


@pytest.mark.asyncio
async def test_mcp_protocol_initialize_list_call_and_errors(tmp_path: Path) -> None:
    sample_py = tmp_path / "sample.py"
    sample_py.write_text(
        "import math\n\nclass Engine:\n    def run(self, x):\n        if x > 0:\n            return math.sqrt(x)\n        return 0\n",
        encoding="utf-8",
    )

    store = GraphMemoryStore(None)
    server = MCPServer(workspace_root=tmp_path, memory_store=store)
    try:
        init = await server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init.error is None
        assert init.result["protocolVersion"] == MCPServer.PROTOCOL_VERSION

        tools = await server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools.result["tools"]}
        assert {"analyze_python_ast", "search_repository", "memory_upsert", "memory_recall", "verify_claim"} <= tool_names

        ast_call = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "analyze_python_ast", "arguments": {"path": "sample.py"}},
            }
        )
        assert ast_call.result["isError"] is False
        sc = ast_call.result["structuredContent"]
        assert sc["classes"][0]["name"] == "Engine"
        assert sc["max_complexity"] >= 2

        # Missing required parameter returns JSON-RPC -32602
        bad_args = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "analyze_python_ast", "arguments": {}},
            }
        )
        assert bad_args.error is not None
        assert bad_args.error.code == -32602

        # Unknown method returns JSON-RPC -32601
        unknown = await server.handle_request({"jsonrpc": "2.0", "id": 5, "method": "nope/method"})
        assert unknown.error is not None
        assert unknown.error.code == -32601

        # Resources list & read
        r_list = await server.handle_request({"jsonrpc": "2.0", "id": 6, "method": "resources/list"})
        assert len(r_list.result["resources"]) == 2
        r_read = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "resources/read",
                "params": {"uri": "memory://graph/stats"},
            }
        )
        assert r_read.error is None
        assert "triples" in r_read.result["contents"][0]["text"]
    finally:
        store.close()
