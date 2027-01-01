from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.agents.orchestrator import MultiAgentOrchestrator
from src.mcp.server import MCPServer
from src.memory.graph_store import GraphMemoryStore, Triple


async def run_benchmark(workspace_root: Path, output_json: Path | None = None) -> dict[str, Any]:
    store = GraphMemoryStore(db_path=None)

    # 1. Multi-hop Knowledge Graph Memory Benchmark (1-hop vs 2-hop recall)
    seed_triples = [
        Triple(subject="MCPServer", relation="implements", object="JSON-RPC 2.0", source="seed"),
        Triple(subject="JSON-RPC 2.0", relation="supports_transport", object="stdio and HTTP", source="seed"),
        Triple(subject="MultiAgentOrchestrator", relation="schedules", object="DAG Waves", source="seed"),
        Triple(subject="DAG Waves", relation="accelerates", object="Parallel MCP Tool Calls", source="seed"),
        Triple(subject="GraphMemoryStore", relation="persists_in", object="SQLite", source="seed"),
        Triple(subject="CriticVerifier", relation="calls", object="verify_claim", source="seed"),
        Triple(subject="verify_claim", relation="prevents", object="Unsupported Claims", source="seed"),
    ]
    for t in seed_triples:
        store.upsert_triple(t)

    multi_hop_tests = [
        ("MCPServer transport", "stdio and HTTP"),
        ("MultiAgentOrchestrator parallel tool calls", "Parallel MCP Tool Calls"),
        ("CriticVerifier unsupported claims", "Unsupported Claims"),
    ]
    hop1_hits = 0
    hop2_hits = 0
    for q, expected_obj in multi_hop_tests:
        r1 = store.recall(q, max_hops=1, limit=10)
        r2 = store.recall(q, max_hops=2, limit=10)
        if any(f["object"] == expected_obj for f in r1["facts"]):
            hop1_hits += 1
        if any(f["object"] == expected_obj for f in r2["facts"]):
            hop2_hits += 1

    # 2. Multi-Agent End-to-End Workflow Benchmark (Sequential vs Parallel DAG)
    server = MCPServer(workspace_root=workspace_root, memory_store=store)
    orch = MultiAgentOrchestrator(mcp_server=server, max_concurrency=4)

    goals = [
        "Analyze MCPServer JSON-RPC protocol handlers and complexity hotspots",
        "Inspect GraphMemoryStore multi-hop recall and SQLite persistence",
        "Map MultiAgentOrchestrator DAG waves and Critic verification flow",
        "Audit repository AST tools and FastAPI MCP endpoint integration",
        "Summarize codebase architecture and verify key class responsibilities",
    ]

    seq_latencies: list[float] = []
    par_latencies: list[float] = []
    coverages: list[float] = []
    tool_calls: list[int] = []

    for g in goals:
        rep_seq = await orch.run(g, parallel=False)
        seq_latencies.append(rep_seq.total_latency_ms)

        rep_par = await orch.run(g, parallel=True)
        par_latencies.append(rep_par.total_latency_ms)
        coverages.append(rep_par.evidence_coverage)
        tool_calls.append(rep_par.tool_calls_executed)

    # 3. Simulated I/O-bound tool latency benchmark (e.g., remote MCP / network calls ~15ms each)
    orig_call = orch._call_mcp_tool

    async def io_simulated_call(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.015)
        return await orig_call(tool_name, arguments)

    orch._call_mcp_tool = io_simulated_call  # type: ignore[method-assign]
    t_s = time.perf_counter()
    await orch.run(goals[0], parallel=False)
    io_seq_ms = round((time.perf_counter() - t_s) * 1000, 2)

    t_p = time.perf_counter()
    await orch.run(goals[0], parallel=True)
    io_par_ms = round((time.perf_counter() - t_p) * 1000, 2)
    io_speedup = round(io_seq_ms / max(io_par_ms, 0.01), 2)

    summary = {
        "goals_evaluated": len(goals),
        "mean_evidence_coverage": round(float(np.mean(coverages)), 4),
        "avg_tool_calls_per_run": round(float(np.mean(tool_calls)), 2),
        "local_sequential_p50_ms": round(float(np.percentile(seq_latencies, 50)), 2),
        "local_parallel_p50_ms": round(float(np.percentile(par_latencies, 50)), 2),
        "local_parallel_p95_ms": round(float(np.percentile(par_latencies, 95)), 2),
        "io_bound_sequential_ms": io_seq_ms,
        "io_bound_parallel_ms": io_par_ms,
        "io_bound_dag_speedup_x": io_speedup,
        "memory_1hop_recall": round(hop1_hits / len(multi_hop_tests), 4),
        "memory_2hop_recall": round(hop2_hits / len(multi_hop_tests), 4),
        "final_graph_stats": store.stats(),
    }

    print("\n=== MCP Multi-Agent Researcher Benchmark ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    store.close()
    return summary


if __name__ == "__main__":
    asyncio.run(run_benchmark(Path("."), Path("data/benchmark_results.json")))
