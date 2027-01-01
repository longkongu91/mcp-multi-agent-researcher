from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any


IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
}


def _safe_resolve(workspace_root: Path, relative_path: str) -> Path:
    root = workspace_root.resolve()
    target = (root / relative_path).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"Path escapes workspace root: {relative_path}")
    return target


def _cyclomatic_complexity(node: ast.AST) -> int:
    complexity = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
            ),
        ):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(0, len(child.values) - 1)
    return complexity


def analyze_python_ast(workspace_root: Path, relative_path: str) -> dict[str, Any]:
    """Extract classes, functions, imports, call targets, and cyclomatic complexity via Python AST."""
    path = _safe_resolve(workspace_root, relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {relative_path}")

    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(path))

    imports: list[str] = []
    classes: list[dict[str, Any]] = []
    functions: list[dict[str, Any]] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.extend(f"{mod}.{alias.name}" if mod else alias.name for alias in node.names)
        elif isinstance(node, ast.ClassDef):
            methods = [
                {
                    "name": item.name,
                    "lineno": item.lineno,
                    "is_async": isinstance(item, ast.AsyncFunctionDef),
                    "complexity": _cyclomatic_complexity(item),
                }
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            classes.append(
                {
                    "name": node.name,
                    "lineno": node.lineno,
                    "bases": [ast.unparse(b) for b in node.bases],
                    "docstring": (ast.get_docstring(node) or "").splitlines()[0]
                    if ast.get_docstring(node)
                    else "",
                    "methods": methods,
                }
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls = sorted(
                {
                    ast.unparse(sub.func)
                    for sub in ast.walk(node)
                    if isinstance(sub, ast.Call)
                }
            )[:12]
            functions.append(
                {
                    "name": node.name,
                    "lineno": node.lineno,
                    "is_async": isinstance(node, ast.AsyncFunctionDef),
                    "args": [a.arg for a in node.args.args],
                    "complexity": _cyclomatic_complexity(node),
                    "calls": calls,
                }
            )

    return {
        "file": str(path.relative_to(workspace_root.resolve())),
        "lines_of_code": len(source.splitlines()),
        "imports": sorted(set(imports)),
        "classes": classes,
        "functions": functions,
        "max_complexity": max(
            [f["complexity"] for f in functions]
            + [m["complexity"] for c in classes for m in c["methods"]]
            + [1]
        ),
    }


def search_repository(
    workspace_root: Path,
    pattern: str,
    file_extensions: list[str] | None = None,
    max_results: int = 20,
) -> dict[str, Any]:
    """Regex/keyword search across workspace files with bounded output and line numbers."""
    root = workspace_root.resolve()
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (file_extensions or [".py", ".md", ".toml", ".yml", ".yaml"])}
    regex = re.compile(pattern, re.IGNORECASE)

    matches: list[dict[str, Any]] = []
    files_scanned = 0

    for path in sorted(root.rglob("*")):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        files_scanned += 1
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue

        rel = str(path.relative_to(root))
        for lineno, line in enumerate(lines, start=1):
            if regex.search(line):
                matches.append(
                    {
                        "file": rel,
                        "line": lineno,
                        "snippet": line.strip()[:180],
                    }
                )
                if len(matches) >= max_results:
                    return {
                        "pattern": pattern,
                        "files_scanned": files_scanned,
                        "truncated": True,
                        "matches": matches,
                    }

    return {
        "pattern": pattern,
        "files_scanned": files_scanned,
        "truncated": False,
        "matches": matches,
    }


def summarize_architecture(workspace_root: Path, max_files: int = 50) -> dict[str, Any]:
    """Builds a Python module dependency graph and identifies architectural hotspots."""
    root = workspace_root.resolve()
    py_files = [
        p
        for p in sorted(root.rglob("*.py"))
        if not any(part in IGNORED_DIRS for part in p.parts)
    ][:max_files]

    modules: list[dict[str, Any]] = []
    internal_edges: list[dict[str, str]] = []
    known_tops = {p.relative_to(root).parts[0] for p in py_files if p.relative_to(root).parts}

    for p in py_files:
        rel = str(p.relative_to(root))
        try:
            info = analyze_python_ast(root, rel)
        except SyntaxError:
            continue

        modules.append(
            {
                "file": rel,
                "loc": info["lines_of_code"],
                "classes": [c["name"] for c in info["classes"]],
                "functions": [f["name"] for f in info["functions"]],
                "max_complexity": info["max_complexity"],
            }
        )
        for imp in info["imports"]:
            top_pkg = imp.split(".")[0]
            if top_pkg in known_tops:
                internal_edges.append({"from": rel, "imports": imp})

    hotspots = sorted(modules, key=lambda m: (m["max_complexity"], m["loc"]), reverse=True)[:5]
    return {
        "total_python_files": len(modules),
        "total_loc": sum(m["loc"] for m in modules),
        "modules": modules,
        "internal_dependencies": internal_edges[:60],
        "complexity_hotspots": hotspots,
    }
