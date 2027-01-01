from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from src.mcp.protocol import (
    JSONRPCError,
    JSONRPCRequest,
    JSONRPCResponse,
    MCPResourceSpec,
    MCPToolSpec,
)
from src.memory.graph_store import GraphMemoryStore, Triple, _tokens
from src.tools.code_tools import (
    analyze_python_ast,
    search_repository,
    summarize_architecture,
)

ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class MCPServer:
    """
    Model Context Protocol (MCP) JSON-RPC 2.0 server supporting both stdio and HTTP transports.
    Exposes code-analysis, knowledge-graph memory, and claim-verification tools & resources.
    """

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        workspace_root: Path | str,
        memory_store: GraphMemoryStore,
        name: str = "mcp-multi-agent-researcher",
        version: str = "1.0.0",
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.memory = memory_store
        self.name = name
        self.version = version

        self._tools: dict[str, tuple[MCPToolSpec, ToolHandler]] = {}
        self._register_builtin_tools()

    def register_tool(self, spec: MCPToolSpec, handler: ToolHandler) -> None:
        self._tools[spec.name] = (spec, handler)

    def _register_builtin_tools(self) -> None:
        async def _tool_ast(args: dict[str, Any]) -> dict[str, Any]:
            return analyze_python_ast(self.workspace_root, str(args["path"]))

        async def _tool_search(args: dict[str, Any]) -> dict[str, Any]:
            return search_repository(
                self.workspace_root,
                pattern=str(args["pattern"]),
                file_extensions=args.get("extensions"),
                max_results=int(args.get("max_results", 20)),
            )

        async def _tool_arch(args: dict[str, Any]) -> dict[str, Any]:
            return summarize_architecture(
                self.workspace_root, max_files=int(args.get("max_files", 50))
            )

        async def _tool_mem_upsert(args: dict[str, Any]) -> dict[str, Any]:
            triple = Triple(
                subject=str(args["subject"]),
                relation=str(args["relation"]),
                object=str(args["object"]),
                confidence=float(args.get("confidence", 0.9)),
                source=str(args.get("source", "mcp_tool")),
            )
            return self.memory.upsert_triple(triple)

        async def _tool_mem_recall(args: dict[str, Any]) -> dict[str, Any]:
            return self.memory.recall(
                query=str(args["query"]),
                max_hops=int(args.get("max_hops", 2)),
                limit=int(args.get("limit", 10)),
            )

        async def _tool_verify(args: dict[str, Any]) -> dict[str, Any]:
            claim = str(args["claim"])
            evidence_texts = [str(e) for e in args.get("evidence", [])]
            recalled = self.memory.recall(claim, max_hops=2, limit=8)
            for fact in recalled["facts"]:
                evidence_texts.append(
                    f"{fact['subject']} {fact['relation']} {fact['object']}"
                )

            claim_toks = _tokens(claim)
            ev_toks: set[str] = set()
            for text in evidence_texts:
                ev_toks.update(_tokens(text))

            overlap = (len(claim_toks & ev_toks) / max(len(claim_toks), 1)) if claim_toks else 0.0
            verdict = (
                "supported"
                if overlap >= 0.55
                else "partially_supported"
                if overlap >= 0.30
                else "unsupported"
            )
            return {
                "claim": claim,
                "verdict": verdict,
                "support_score": round(overlap, 4),
                "matched_memory_facts": len(recalled["facts"]),
                "evidence_items_checked": len(evidence_texts),
            }

        self.register_tool(
            MCPToolSpec(
                name="analyze_python_ast",
                description="Parse a Python file into classes, functions, imports, call targets, and cyclomatic complexity.",
                inputSchema={
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Relative file path"}},
                    "required": ["path"],
                },
            ),
            _tool_ast,
        )
        self.register_tool(
            MCPToolSpec(
                name="search_repository",
                description="Search repository source and docs using regex patterns with line-numbered snippets.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "extensions": {"type": "array", "items": {"type": "string"}},
                        "max_results": {"type": "integer", "default": 20},
                    },
                    "required": ["pattern"],
                },
            ),
            _tool_search,
        )
        self.register_tool(
            MCPToolSpec(
                name="summarize_architecture",
                description="Build a Python module dependency graph and rank complexity hotspots across the workspace.",
                inputSchema={
                    "type": "object",
                    "properties": {"max_files": {"type": "integer", "default": 50}},
                },
            ),
            _tool_arch,
        )
        self.register_tool(
            MCPToolSpec(
                name="memory_upsert",
                description="Store an entity-relation triple into the persistent SQLite Knowledge Graph memory.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "relation": {"type": "string"},
                        "object": {"type": "string"},
                        "confidence": {"type": "number", "default": 0.9},
                        "source": {"type": "string", "default": "mcp_tool"},
                    },
                    "required": ["subject", "relation", "object"],
                },
            ),
            _tool_mem_upsert,
        )
        self.register_tool(
            MCPToolSpec(
                name="memory_recall",
                description="Multi-hop BFS knowledge-graph + episodic memory recall for a query.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_hops": {"type": "integer", "default": 2},
                        "limit": {"type": "integer", "default": 10},
                    },
                    "required": ["query"],
                },
            ),
            _tool_mem_recall,
        )
        self.register_tool(
            MCPToolSpec(
                name="verify_claim",
                description="Audit a claim against tool evidence and knowledge-graph memory.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "evidence": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["claim"],
                },
            ),
            _tool_verify,
        )

    def _validate_required(self, schema: dict[str, Any], arguments: dict[str, Any]) -> list[str]:
        required = schema.get("required", [])
        return [field for field in required if field not in arguments or arguments[field] is None]

    async def handle_request(self, raw: dict[str, Any]) -> JSONRPCResponse:
        try:
            req = JSONRPCRequest.model_validate(raw)
        except Exception as exc:
            return JSONRPCResponse(
                id=raw.get("id") if isinstance(raw, dict) else None,
                error=JSONRPCError(code=-32600, message=f"Invalid Request: {exc}"),
            )

        method = req.method
        params = req.params or {}

        if method == "initialize":
            return JSONRPCResponse(
                id=req.id,
                result={
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "serverInfo": {"name": self.name, "version": self.version},
                    "capabilities": {"tools": {}, "resources": {}},
                },
            )

        if method == "ping":
            return JSONRPCResponse(id=req.id, result={"ok": True})

        if method == "tools/list":
            return JSONRPCResponse(
                id=req.id,
                result={"tools": [spec.model_dump() for spec, _ in self._tools.values()]},
            )

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if tool_name not in self._tools:
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError(code=-32601, message=f"Unknown tool: {tool_name}"),
                )
            spec, handler = self._tools[tool_name]
            missing = self._validate_required(spec.inputSchema, arguments)
            if missing:
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError(
                        code=-32602,
                        message=f"Missing required arguments for {tool_name}: {missing}",
                    ),
                )
            try:
                payload = await handler(arguments)
                return JSONRPCResponse(
                    id=req.id,
                    result={
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                )
            except Exception as exc:
                return JSONRPCResponse(
                    id=req.id,
                    result={
                        "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                        "isError": True,
                    },
                )

        if method == "resources/list":
            resources = [
                MCPResourceSpec(
                    uri="memory://graph/stats",
                    name="Knowledge Graph Memory Stats",
                    description="Counts of entities, relation triples, and episodic summaries.",
                ),
                MCPResourceSpec(
                    uri="workspace://architecture/summary",
                    name="Workspace Architecture Summary",
                    description="Module dependency graph and complexity hotspots.",
                ),
            ]
            return JSONRPCResponse(
                id=req.id,
                result={"resources": [r.model_dump() for r in resources]},
            )

        if method == "resources/read":
            uri = params.get("uri")
            if uri == "memory://graph/stats":
                data = self.memory.stats()
            elif uri == "workspace://architecture/summary":
                data = summarize_architecture(self.workspace_root)
            else:
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError(code=-32602, message=f"Unknown resource URI: {uri}"),
                )
            return JSONRPCResponse(
                id=req.id,
                result={
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(data, indent=2),
                        }
                    ]
                },
            )

        return JSONRPCResponse(
            id=req.id,
            error=JSONRPCError(code=-32601, message=f"Method not found: {method}"),
        )


async def run_stdio_server(workspace_root: Path, memory_db_path: Path) -> None:
    """Line-delimited JSON-RPC 2.0 stdio loop compatible with MCP hosts (Claude Desktop / Cursor)."""
    store = GraphMemoryStore(memory_db_path)
    server = MCPServer(workspace_root=workspace_root, memory_store=store)
    loop = asyncio.get_running_loop()

    try:
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                err = JSONRPCResponse(
                    error=JSONRPCError(code=-32700, message=f"Parse error: {exc}")
                )
                sys.stdout.write(err.model_dump_json(exclude_none=True) + "\n")
                sys.stdout.flush()
                continue

            resp = await server.handle_request(raw)
            if raw.get("id") is not None:
                sys.stdout.write(resp.model_dump_json(exclude_none=True) + "\n")
                sys.stdout.flush()
    finally:
        store.close()
