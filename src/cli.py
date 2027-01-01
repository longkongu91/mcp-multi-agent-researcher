from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.agents.orchestrator import MultiAgentOrchestrator
from src.mcp.server import MCPServer, run_stdio_server
from src.memory.graph_store import GraphMemoryStore


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mcp-researcher",
        description="MCP Multi-Agent Codebase & Research Assistant CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stdio = sub.add_parser("mcp-stdio", help="Run JSON-RPC 2.0 MCP server over stdio")
    p_stdio.add_argument("--workspace", type=Path, default=Path("."))
    p_stdio.add_argument("--memory-db", type=Path, default=Path("data/graph_memory.sqlite3"))

    p_run = sub.add_parser("research", help="Run DAG multi-agent research over a workspace")
    p_run.add_argument("goal", type=str)
    p_run.add_argument("--workspace", type=Path, default=Path("."))
    p_run.add_argument("--memory-db", type=Path, default=Path("data/graph_memory.sqlite3"))
    p_run.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args()

    if args.command == "mcp-stdio":
        asyncio.run(run_stdio_server(args.workspace, args.memory_db))
    elif args.command == "research":
        store = GraphMemoryStore(args.memory_db)
        try:
            server = MCPServer(workspace_root=args.workspace, memory_store=store)
            orch = MultiAgentOrchestrator(mcp_server=server)
            report = asyncio.run(orch.run(args.goal, parallel=True))
            if args.as_json:
                print(json.dumps(report.model_dump(), indent=2))
            else:
                print(report.summary)
                print(
                    f"\n[Metrics] waves={report.dag_waves} | tool_calls={report.tool_calls_executed} | "
                    f"evidence_coverage={report.evidence_coverage:.0%} | latency={report.total_latency_ms:.2f}ms"
                )
        finally:
            store.close()


if __name__ == "__main__":
    main()
