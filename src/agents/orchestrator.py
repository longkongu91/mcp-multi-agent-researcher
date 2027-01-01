from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Any

import httpx
from pydantic import BaseModel, Field

from src.mcp.server import MCPServer


class PlanStep(BaseModel):
    step_id: str
    role: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)


class StepResult(BaseModel):
    step_id: str
    role: str
    tool_name: str
    wave: int
    status: str  # "ok" | "error" | "timeout"
    latency_ms: float
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class VerifiedFinding(BaseModel):
    claim: str
    verdict: str
    support_score: float
    source_steps: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    run_id: str
    goal: str
    summary: str
    findings: list[VerifiedFinding] = Field(default_factory=list)
    evidence_coverage: float = Field(ge=0.0, le=1.0)
    dag_waves: int
    tool_calls_executed: int
    memory_triples_added: int
    total_latency_ms: float
    step_results: list[StepResult] = Field(default_factory=list)


class PlannerAgent:
    """Decomposes a research/engineering goal into a dependency DAG of MCP tool calls."""

    KEYWORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{3,}")
    STOP = {
        "what", "does", "this", "that", "with", "from", "have", "about",
        "analyze", "explain", "check", "find", "show", "codebase", "project",
        "repository", "architecture", "system", "research", "using", "into",
    }

    def create_plan(self, goal: str) -> list[PlanStep]:
        terms = [
            t.lower()
            for t in self.KEYWORD_RE.findall(goal)
            if t.lower() not in self.STOP
        ]
        unique_terms = list(dict.fromkeys(terms))[:3]
        primary_pattern = "|".join(unique_terms) if unique_terms else "class |def "

        # Wave 1 (parallel independent reconnaissance)
        steps = [
            PlanStep(
                step_id="s1_arch",
                role="architecture_analyst",
                tool_name="summarize_architecture",
                arguments={"max_files": 40},
                depends_on=[],
            ),
            PlanStep(
                step_id="s2_search",
                role="code_searcher",
                tool_name="search_repository",
                arguments={"pattern": primary_pattern, "max_results": 15},
                depends_on=[],
            ),
            PlanStep(
                step_id="s3_memory",
                role="memory_retriever",
                tool_name="memory_recall",
                arguments={"query": goal, "max_hops": 2, "limit": 8},
                depends_on=[],
            ),
        ]

        # Wave 2 (depends on Wave 1 outputs: inspect top 2 hotspot files via AST in parallel)
        steps.extend(
            [
                PlanStep(
                    step_id="s4_ast_hotspot_1",
                    role="ast_inspector",
                    tool_name="analyze_python_ast",
                    arguments={"path": "$HOTSPOT_0"},
                    depends_on=["s1_arch"],
                ),
                PlanStep(
                    step_id="s5_ast_hotspot_2",
                    role="ast_inspector",
                    tool_name="analyze_python_ast",
                    arguments={"path": "$HOTSPOT_1"},
                    depends_on=["s1_arch"],
                ),
            ]
        )
        return steps


class MultiAgentOrchestrator:
    """
    Coordinates Planner -> Parallel MCP Specialist Workers (DAG Waves) -> Critic/Verifier ->
    Persistent Graph Memory Write-Back.
    """

    def __init__(
        self,
        mcp_server: MCPServer,
        max_concurrency: int = 4,
        tool_timeout_seconds: float = 10.0,
        max_tool_calls: int = 24,
        openai_api_key: str | None = None,
        openai_base_url: str = "https://api.openai.com/v1",
        llm_model: str = "gpt-4o-mini",
    ) -> None:
        self.mcp = mcp_server
        self.planner = PlannerAgent()
        self.max_concurrency = max_concurrency
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_tool_calls = max_tool_calls
        self.openai_api_key = openai_api_key
        self.openai_base_url = openai_base_url.rstrip("/")
        self.llm_model = llm_model

    async def _call_mcp_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        resp = await asyncio.wait_for(
            self.mcp.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": str(uuid.uuid4())[:8],
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
            ),
            timeout=self.tool_timeout_seconds,
        )
        if resp.error is not None:
            raise RuntimeError(f"MCP error {resp.error.code}: {resp.error.message}")
        result = resp.result or {}
        if result.get("isError"):
            text = result.get("content", [{}])[0].get("text", "Unknown tool error")
            raise RuntimeError(text)
        return result.get("structuredContent", {})

    @staticmethod
    def _resolve_dynamic_args(
        step: PlanStep, completed: dict[str, StepResult]
    ) -> dict[str, Any] | None:
        args = dict(step.arguments)
        path_val = args.get("path")
        if isinstance(path_val, str) and path_val.startswith("$HOTSPOT_"):
            idx = int(path_val.split("_")[1])
            arch_out = completed.get("s1_arch")
            if not arch_out or arch_out.status != "ok":
                return None
            hotspots = arch_out.output.get("complexity_hotspots", [])
            if idx >= len(hotspots):
                return None
            args["path"] = hotspots[idx]["file"]
        return args

    async def _execute_dag(
        self, plan: list[PlanStep], parallel: bool = True
    ) -> tuple[list[StepResult], int]:
        remaining = {s.step_id: s for s in plan}
        completed: dict[str, StepResult] = {}
        ordered_results: list[StepResult] = []
        semaphore = asyncio.Semaphore(self.max_concurrency if parallel else 1)
        wave_num = 0
        tool_calls_used = 0

        async def run_one(step: PlanStep, wave: int) -> StepResult | None:
            nonlocal tool_calls_used
            resolved = self._resolve_dynamic_args(step, completed)
            if resolved is None:
                return None
            if tool_calls_used >= self.max_tool_calls:
                return StepResult(
                    step_id=step.step_id,
                    role=step.role,
                    tool_name=step.tool_name,
                    wave=wave,
                    status="error",
                    latency_ms=0.0,
                    error="Tool call budget exceeded",
                )

            async with semaphore:
                tool_calls_used += 1
                t0 = time.perf_counter()
                try:
                    out = await self._call_mcp_tool(step.tool_name, resolved)
                    return StepResult(
                        step_id=step.step_id,
                        role=step.role,
                        tool_name=step.tool_name,
                        wave=wave,
                        status="ok",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                        output=out,
                    )
                except asyncio.TimeoutError:
                    return StepResult(
                        step_id=step.step_id,
                        role=step.role,
                        tool_name=step.tool_name,
                        wave=wave,
                        status="timeout",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                        error="Tool execution timed out",
                    )
                except Exception as exc:
                    return StepResult(
                        step_id=step.step_id,
                        role=step.role,
                        tool_name=step.tool_name,
                        wave=wave,
                        status="error",
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                        error=str(exc),
                    )

        while remaining:
            ready = [
                s
                for s in remaining.values()
                if all(dep in completed for dep in s.depends_on)
            ]
            if not ready:
                raise RuntimeError("Cycle detected in agent execution DAG")
            wave_num += 1
            for s in ready:
                del remaining[s.step_id]

            if parallel:
                wave_outputs = await asyncio.gather(*(run_one(s, wave_num) for s in ready))
            else:
                wave_outputs = [await run_one(s, wave_num) for s in ready]

            for res in wave_outputs:
                if res is not None:
                    completed[res.step_id] = res
                    ordered_results.append(res)

        return ordered_results, wave_num

    async def _synthesize_and_verify(
        self,
        run_id: str,
        goal: str,
        results: list[StepResult],
        parallel: bool = True,
    ) -> tuple[str, list[VerifiedFinding], float, int]:
        evidence_corpus: list[str] = []
        candidate_claims: list[tuple[str, list[str]]] = []
        triples_to_store: list[tuple[str, str, str]] = []

        for r in results:
            if r.status != "ok":
                continue
            out = r.output
            if r.tool_name == "summarize_architecture":
                n_files = out.get("total_python_files", 0)
                loc = out.get("total_loc", 0)
                hotspots = out.get("complexity_hotspots", [])
                hs_names = [h["file"] for h in hotspots[:3]]
                evidence_corpus.append(
                    f"Workspace has {n_files} Python files totaling {loc} LOC. "
                    f"Top complexity hotspots: {', '.join(hs_names)}."
                )
                candidate_claims.append(
                    (
                        f"The codebase contains {n_files} Python modules ({loc} lines of code) "
                        f"with top complexity hotspots in {', '.join(hs_names[:2]) or 'core modules'}.",
                        [r.step_id],
                    )
                )
                for h in hotspots[:2]:
                    triples_to_store.append(
                        (h["file"], "has_complexity_hotspot", f"cyclomatic_{h['max_complexity']}")
                    )
                    for cls_name in h.get("classes", [])[:2]:
                        triples_to_store.append((h["file"], "defines_class", cls_name))

            elif r.tool_name == "search_repository":
                matches = out.get("matches", [])
                matched_files = sorted({m["file"] for m in matches})[:5]
                snippets = " ".join(m["snippet"] for m in matches[:6])
                evidence_corpus.append(
                    f"Search pattern {out.get('pattern')} matched {len(matches)} lines across "
                    f"{', '.join(matched_files)}. {snippets}"
                )
                if matches:
                    candidate_claims.append(
                        (
                            f"Repository search matched {len(matches)} references across "
                            f"{', '.join(matched_files[:3])}.",
                            [r.step_id],
                        )
                    )

            elif r.tool_name == "analyze_python_ast":
                fname = out.get("file", "module")
                cls_names = [c["name"] for c in out.get("classes", [])]
                fn_names = [f["name"] for f in out.get("functions", [])]
                evidence_corpus.append(
                    f"AST analysis of {fname}: classes {', '.join(cls_names)}; "
                    f"functions {', '.join(fn_names)}; max complexity {out.get('max_complexity')}."
                )
                candidate_claims.append(
                    (
                        f"Module {fname} defines {len(cls_names)} classes ({', '.join(cls_names[:3]) or 'none'}) "
                        f"and {len(fn_names)} top-level functions with max cyclomatic complexity {out.get('max_complexity')}.",
                        [r.step_id],
                    )
                )

            elif r.tool_name == "memory_recall":
                facts = out.get("facts", [])
                if facts:
                    fact_strs = [f"{f['subject']} {f['relation']} {f['object']}" for f in facts[:5]]
                    evidence_corpus.extend(fact_strs)
                    candidate_claims.append(
                        (
                            f"Graph memory recalled {len(facts)} relevant architectural facts, "
                            f"including {fact_strs[0]}.",
                            [r.step_id],
                        )
                    )

        # Write verified architectural triples into persistent Knowledge Graph via MCP
        if parallel:
            upsert_tasks = [
                self._call_mcp_tool(
                    "memory_upsert",
                    {
                        "subject": subj,
                        "relation": rel,
                        "object": obj,
                        "confidence": 0.95,
                        "source": f"run:{run_id}",
                    },
                )
                for subj, rel, obj in triples_to_store[:8]
            ]
            if upsert_tasks:
                await asyncio.gather(*upsert_tasks)
            triples_added = len(upsert_tasks)

            verify_outputs = await asyncio.gather(
                *(
                    self._call_mcp_tool(
                        "verify_claim", {"claim": claim, "evidence": evidence_corpus}
                    )
                    for claim, _ in candidate_claims
                )
            )
        else:
            triples_added = 0
            for subj, rel, obj in triples_to_store[:8]:
                await self._call_mcp_tool(
                    "memory_upsert",
                    {
                        "subject": subj,
                        "relation": rel,
                        "object": obj,
                        "confidence": 0.95,
                        "source": f"run:{run_id}",
                    },
                )
                triples_added += 1

            verify_outputs = []
            for claim, _ in candidate_claims:
                verify_outputs.append(
                    await self._call_mcp_tool(
                        "verify_claim", {"claim": claim, "evidence": evidence_corpus}
                    )
                )
        verified_findings: list[VerifiedFinding] = [
            VerifiedFinding(
                claim=claim,
                verdict=v_res["verdict"],
                support_score=v_res["support_score"],
                source_steps=srcs,
            )
            for (claim, srcs), v_res in zip(candidate_claims, verify_outputs)
        ]

        supported_count = sum(
            1 for f in verified_findings if f.verdict in ("supported", "partially_supported")
        )
        coverage = (
            round(supported_count / len(verified_findings), 4) if verified_findings else 0.0
        )

        # Optional LLM polish if API key provided; otherwise deterministic grounded summary
        summary = await self._compose_summary(goal, verified_findings)
        self.mcp.memory.add_episode(
            session_id=run_id,
            summary=f"Goal: {goal} | Verified {supported_count}/{len(verified_findings)} findings.",
            tags=["multi_agent_research", "verified"],
        )
        return summary, verified_findings, coverage, triples_added

    async def _compose_summary(self, goal: str, findings: list[VerifiedFinding]) -> str:
        if not findings:
            return f"No verified findings collected for goal: {goal}"

        if self.openai_api_key:
            try:
                bullets = "\n".join(
                    f"- [{f.verdict} | {f.support_score:.2f}] {f.claim}" for f in findings
                )
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        f"{self.openai_base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self.openai_api_key}"},
                        json={
                            "model": self.llm_model,
                            "temperature": 0.1,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "Synthesize a concise engineering brief strictly from verified claims.",
                                },
                                {
                                    "role": "user",
                                    "content": f"Goal: {goal}\n\nVerified Findings:\n{bullets}",
                                },
                            ],
                        },
                    )
                    resp.raise_for_status()
                    return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                pass

        lines = [f"Research Summary for: {goal}"]
        for f in findings:
            lines.append(f"- ({f.verdict}, score={f.support_score:.2f}) {f.claim}")
        return "\n".join(lines)

    async def run(self, goal: str, parallel: bool = True) -> ResearchReport:
        t0 = time.perf_counter()
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        plan = self.planner.create_plan(goal)
        step_results, waves = await self._execute_dag(plan, parallel=parallel)
        summary, findings, coverage, triples_added = await self._synthesize_and_verify(
            run_id, goal, step_results, parallel=parallel
        )
        total_ms = round((time.perf_counter() - t0) * 1000, 3)

        return ResearchReport(
            run_id=run_id,
            goal=goal,
            summary=summary,
            findings=findings,
            evidence_coverage=coverage,
            dag_waves=waves,
            tool_calls_executed=len(step_results) + triples_added + len(findings),
            memory_triples_added=triples_added,
            total_latency_ms=total_ms,
            step_results=step_results,
        )
