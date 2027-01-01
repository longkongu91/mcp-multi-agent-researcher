# MCP Multi-Agent Codebase & Research Assistant

A **Model Context Protocol (MCP)** JSON-RPC 2.0 server and **DAG Multi-Agent Orchestrator** combining **parallel specialist agents**, **Python AST architecture & complexity analysis**, **persistent SQLite Knowledge Graph memory (multi-hop BFS recall)**, and a **Critic claim-verification loop**.

> Inspired by production MCP & multi-agent workflows in [ai-engineering-hub](https://github.com/patchy631/ai-engineering-hub) — exposes standard `stdio` and Streamable HTTP JSON-RPC 2.0 transports so it plugs directly into **Claude Desktop, Cursor, or custom agent runtimes**, while running completely self-contained offline or with any OpenAI-compatible LLM.

---

## Architecture

```mermaid
flowchart TD
    U["User / MCP Host (Claude Desktop, Cursor, REST)"] --> P["Planner Agent (Dependency DAG)"]
    P --> W1["Wave 1: Parallel Specialist Workers"]
    W1 --> T1["MCP: summarize_architecture"]
    W1 --> T2["MCP: search_repository"]
    W1 --> T3["MCP: memory_recall (2-hop BFS)"]
    T1 --> W2["Wave 2: Dynamic Hotspot Workers"]
    W2 --> T4["MCP: analyze_python_ast (Hotspot #1)"]
    W2 --> T5["MCP: analyze_python_ast (Hotspot #2)"]
    T2 --> C["Critic & Verifier Agent"]
    T3 --> C
    T4 --> C
    T5 --> C
    C --> M["MCP: memory_upsert (SQLite Knowledge Graph)"]
    C --> V["MCP: verify_claim (Evidence Audit)"]
    V --> R["Verified Research Report + Execution Trace"]
```

---

## Key Engineering Highlights

- **Spec-Compliant MCP Server (JSON-RPC 2.0)**: Implements `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, and `resources/read` with JSON Schema input validation and standard JSON-RPC error codes over both **stdio** (`src/mcp/server.py`) and **FastAPI HTTP** (`/mcp`).
- **6 Built-In Engineering & Memory MCP Tools**: `analyze_python_ast`, `search_repository`, `summarize_architecture`, `memory_upsert`, `memory_recall`, and `verify_claim`.
- **DAG Multi-Agent Orchestration**: Topologically executes dependency waves with `asyncio.gather`, bounded concurrency (`asyncio.Semaphore`), per-tool timeouts, dynamic upstream argument injection (`$HOTSPOT_0`), and call-budget enforcement (`src/agents/orchestrator.py`).
- **Persistent Graph & Episodic Memory**: SQLite-backed entity-relation triple store with undirected multi-hop BFS traversal + episodic session logs (`src/memory/graph_store.py`).
- **Critic / Hallucination Guard**: Audits every synthesized architectural finding against raw tool evidence and graph memory before persisting verified triples back to memory.

---

## Reproducible Benchmark Results

Run the built-in multi-agent DAG & multi-hop memory benchmark:

```bash
PYTHONPATH=. python3 -m src.eval.benchmark
```

| Metric | Measured Result |
|---|---:|
| Multi-Agent Evidence Verification Coverage | **100%** (`1.000`) |
| Parallel DAG Speedup (I/O-bound MCP calls) | **2.64x** (`279.6 ms -> 106.1 ms`) |
| Knowledge Graph Recall (1-Hop vs 2-Hop BFS) | `66.7%` -> **100%** (`+33.3 pts`) |
| Local End-to-End Multi-Agent Latency (P50 / P95) | `17.29 ms` / `17.46 ms` |
| Avg MCP Tool Calls Orchestrated per Run | `16.0` (across 2 DAG waves) |

---

## Quickstart

### 1. Install & Run Tests
```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -v
```

### 2. Run Multi-Agent Research from CLI
```bash
PYTHONPATH=. python3 -m src.cli research \
  "Analyze MCPServer protocol handlers and GraphMemoryStore recall" \
  --workspace .
```

### 3. Run as an MCP Server (stdio — Claude Desktop / Cursor)
Add to your MCP client config:
```json
{
  "mcpServers": {
    "multi-agent-researcher": {
      "command": "python3",
      "args": ["-m", "src.cli", "mcp-stdio", "--workspace", "/path/to/your/repo"]
    }
  }
}
```

### 4. Run FastAPI HTTP + MCP Server or Docker
```bash
uvicorn src.api.app:app --reload --port 8001
# or
docker compose up --build
```

Example HTTP JSON-RPC MCP call:
```bash
curl -X POST http://localhost:8001/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}'
```

---

## Project Structure

```text
mcp-multi-agent-researcher/
├── src/
│   ├── config.py                # Pydantic v2 settings
│   ├── cli.py                   # CLI entrypoints (`mcp-stdio` and `research`)
│   ├── mcp/
│   │   ├── protocol.py          # JSON-RPC 2.0 & MCP Tool/Resource models
│   │   └── server.py            # MCP Server (6 tools, 2 resources, stdio loop)
│   ├── memory/
│   │   └── graph_store.py       # SQLite Entity-Relation Graph + 2-hop BFS + Episodes
│   ├── tools/
│   │   └── code_tools.py        # Python AST analyzer, regex search, architecture mapper
│   ├── agents/
│   │   └── orchestrator.py      # Planner DAG, parallel worker pool, Critic verifier
│   ├── api/app.py               # FastAPI server (`/mcp`, `/v1/research`, `/v1/memory/stats`)
│   └── eval/benchmark.py        # Parallel speedup, multi-hop recall & coverage benchmark
├── tests/                       # MCP protocol, graph memory, DAG orchestrator & API tests
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```
