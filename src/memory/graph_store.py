from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import deque
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1}


class Triple(BaseModel):
    subject: str
    relation: str
    object: str
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    source: str = "agent"
    created_at: float = Field(default_factory=time.time)


class Episode(BaseModel):
    episode_id: int | None = None
    session_id: str
    summary: str
    tags: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)


class GraphMemoryStore:
    """
    Persistent SQLite Entity-Relation Knowledge Graph & Episodic Memory.
    Supports multi-hop BFS neighborhood traversal + lexical relevance scoring.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else None
        self._conn = self._open_connection()
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        if self.db_path is None:
            return sqlite3.connect(":memory:", check_same_thread=False)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS triples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                relation TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL NOT NULL,
                source TEXT NOT NULL,
                created_at REAL NOT NULL,
                UNIQUE(subject, relation, object)
            );
            CREATE INDEX IF NOT EXISTS idx_triples_subject ON triples(subject);
            CREATE INDEX IF NOT EXISTS idx_triples_object ON triples(object);

            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def upsert_triple(self, triple: Triple) -> dict[str, Any]:
        subj = _norm(triple.subject)
        rel = _norm(triple.relation)
        obj = _norm(triple.object)
        self._conn.execute(
            """
            INSERT INTO triples (subject, relation, object, confidence, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(subject, relation, object) DO UPDATE SET
                confidence = MAX(confidence, excluded.confidence),
                source = excluded.source,
                created_at = excluded.created_at
            """,
            (subj, rel, obj, triple.confidence, triple.source, triple.created_at),
        )
        self._conn.commit()
        return {"subject": subj, "relation": rel, "object": obj, "confidence": triple.confidence}

    def add_episode(self, session_id: str, summary: str, tags: list[str] | None = None) -> int:
        cur = self._conn.execute(
            "INSERT INTO episodes (session_id, summary, tags_json, created_at) VALUES (?, ?, ?, ?)",
            (session_id, _norm(summary), json.dumps(tags or []), time.time()),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def all_triples(self) -> list[Triple]:
        rows = self._conn.execute(
            "SELECT subject, relation, object, confidence, source, created_at FROM triples"
        ).fetchall()
        return [
            Triple(
                subject=r[0],
                relation=r[1],
                object=r[2],
                confidence=r[3],
                source=r[4],
                created_at=r[5],
            )
            for r in rows
        ]

    def recall(self, query: str, max_hops: int = 2, limit: int = 10) -> dict[str, Any]:
        """Hybrid lexical seed selection + multi-hop BFS graph expansion + episodic recall."""
        q_toks = _tokens(query)
        triples = self.all_triples()

        # Build undirected adjacency index for multi-hop graph traversal
        adjacency: dict[str, list[Triple]] = {}
        entity_seed_scores: dict[str, float] = {}

        for t in triples:
            adjacency.setdefault(t.subject.lower(), []).append(t)
            adjacency.setdefault(t.object.lower(), []).append(t)
            for ent in (t.subject, t.object):
                ent_toks = _tokens(ent)
                if ent_toks and q_toks:
                    overlap = len(q_toks & ent_toks) / len(q_toks)
                    if overlap > 0:
                        key = ent.lower()
                        entity_seed_scores[key] = max(entity_seed_scores.get(key, 0.0), overlap)

        # Multi-hop BFS from matched seed entities
        visited_entities: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque()
        for ent, score in sorted(entity_seed_scores.items(), key=lambda x: x[1], reverse=True)[:5]:
            visited_entities[ent] = 0
            queue.append((ent, 0))

        candidate_triples: dict[tuple[str, str, str], tuple[float, int, Triple]] = {}

        while queue:
            curr_ent, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in adjacency.get(curr_ent, ()):
                key = (edge.subject, edge.relation, edge.object)
                hop = depth + 1
                edge_toks = _tokens(f"{edge.subject} {edge.relation} {edge.object}")
                lex_overlap = (len(q_toks & edge_toks) / max(len(q_toks), 1)) if q_toks else 0.0
                hop_decay = 1.0 / (1.0 + 0.55 * (hop - 1))
                score = round((0.55 * lex_overlap + 0.45 * edge.confidence) * hop_decay, 4)

                prev = candidate_triples.get(key)
                if prev is None or score > prev[0]:
                    candidate_triples[key] = (score, hop, edge)

                for nxt in (edge.subject.lower(), edge.object.lower()):
                    if nxt not in visited_entities:
                        visited_entities[nxt] = hop
                        queue.append((nxt, hop))

        # Also score direct lexical hits on relation/object even without entity seed
        for t in triples:
            key = (t.subject, t.relation, t.object)
            t_toks = _tokens(f"{t.subject} {t.relation} {t.object}")
            overlap = (len(q_toks & t_toks) / max(len(q_toks), 1)) if q_toks else 0.0
            if overlap > 0 and key not in candidate_triples:
                score = round(0.65 * overlap + 0.35 * t.confidence, 4)
                candidate_triples[key] = (score, 1, t)

        ranked_facts = sorted(candidate_triples.values(), key=lambda x: x[0], reverse=True)[:limit]

        # Recall matching episodic summaries
        ep_rows = self._conn.execute(
            "SELECT id, session_id, summary, tags_json, created_at FROM episodes ORDER BY created_at DESC"
        ).fetchall()
        scored_episodes: list[tuple[float, dict[str, Any]]] = []
        for r in ep_rows:
            tags = json.loads(r[3])
            ep_toks = _tokens(f"{r[2]} {' '.join(tags)}")
            ov = (len(q_toks & ep_toks) / max(len(q_toks), 1)) if q_toks else 0.0
            if ov > 0:
                scored_episodes.append(
                    (
                        round(ov, 4),
                        {
                            "episode_id": r[0],
                            "session_id": r[1],
                            "summary": r[2],
                            "tags": tags,
                            "score": round(ov, 4),
                        },
                    )
                )
        scored_episodes.sort(key=lambda x: x[0], reverse=True)

        return {
            "query": query,
            "facts": [
                {
                    "subject": t.subject,
                    "relation": t.relation,
                    "object": t.object,
                    "confidence": t.confidence,
                    "hop_distance": hop,
                    "score": score,
                    "source": t.source,
                }
                for score, hop, t in ranked_facts
            ],
            "episodes": [ep for _, ep in scored_episodes[:5]],
            "graph_stats": self.stats(),
        }

    def stats(self) -> dict[str, int]:
        n_triples = self._conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
        n_episodes = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        entities = set()
        for s, o in self._conn.execute("SELECT subject, object FROM triples").fetchall():
            entities.add(s)
            entities.add(o)
        return {
            "entities": len(entities),
            "triples": int(n_triples),
            "episodes": int(n_episodes),
        }

    def close(self) -> None:
        self._conn.close()
