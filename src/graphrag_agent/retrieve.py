"""Retrieval strategies over a GraphRAGIndex.

- vector:  plain dense retrieval over chunks (the baseline)
- local:   link query entities -> expand their graph neighbourhood -> rank the chunks
           that mention / connect those entities (good for multi-hop questions)
- global:  rank community reports (good for "overall / themes / summarize" questions)
- hybrid:  reciprocal-rank fusion of vector + local
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graph import entity_key
from .index import GraphRAGIndex
from .llm import Embedder

MODES = ("vector", "local", "global", "hybrid")


@dataclass
class Evidence:
    id: str              # chunk id ("doc#3") or community id ("community:2")
    text: str
    score: float
    source: str          # which strategy produced it
    doc_id: str | None = None
    entities: list[str] = field(default_factory=list)

    def cite(self) -> str:
        return f"[{self.id}]"


@dataclass
class RetrievalResult:
    query: str
    mode: str
    evidence: list[Evidence]
    linked_entities: list[str]
    triples: list[dict]


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion: robust to score scales that are not comparable."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return scores


class Retriever:
    def __init__(self, index: GraphRAGIndex, embedder: Embedder):
        self.ix = index
        self.embedder = embedder

    def _qvec(self, query: str) -> np.ndarray:
        return self.embedder.embed([query])[0]

    # ---------- entity linking ----------
    def link_entities(self, query: str, top_k: int = 5, min_sim: float = 0.35) -> list[str]:
        """Exact (case-insensitive) mentions first, then nearest entity names by embedding."""
        q = query.casefold()
        exact = [n for n in self.ix.entity_names if len(n) > 2 and entity_key(n) in q]
        exact.sort(key=len, reverse=True)
        linked = list(dict.fromkeys(exact))
        if len(linked) < top_k and len(self.ix.entity_names):
            sims = self.ix.entity_vecs @ self._qvec(query)
            for i in np.argsort(-sims)[: top_k * 2]:
                name = self.ix.entity_names[i]
                if sims[i] >= min_sim and name not in linked:
                    linked.append(name)
                if len(linked) >= top_k:
                    break
        return linked[:top_k]

    # ---------- strategies ----------
    def vector(self, query: str, k: int = 6) -> list[Evidence]:
        sims = self.ix.chunk_vecs @ self._qvec(query)
        out = []
        for i in np.argsort(-sims)[:k]:
            c = self.ix.chunks[i]
            out.append(Evidence(c.chunk_id, c.text, float(sims[i]), "vector", c.doc_id))
        return out

    def local(self, query: str, k: int = 6, hops: int = 1) -> tuple[list[Evidence], list[str], list[dict]]:
        linked = self.link_entities(query)
        if not linked:
            return [], [], []
        keys = self.ix.kg.neighborhood(linked, hops=hops)
        support = self.ix.kg.chunks_for(keys)
        if not support:
            return [], linked, []
        qv = self._qvec(query)
        id_to_row = {c.chunk_id: i for i, c in enumerate(self.ix.chunks)}
        scored = []
        max_support = max(support.values())
        for cid, s in support.items():
            sim = float(self.ix.chunk_vecs[id_to_row[cid]] @ qv)
            scored.append((0.5 * (s / max_support) + 0.5 * sim, cid))  # graph support + relevance
        scored.sort(reverse=True)
        names = [self.ix.kg.g.nodes[key]["name"] for key in keys]
        out = []
        for score, cid in scored[:k]:
            c = self.ix.chunk_by_id[cid]
            ents = [n for n in names if entity_key(n) in c.text.casefold()][:8]
            out.append(Evidence(cid, c.text, score, "local", c.doc_id, ents))
        return out, linked, self.ix.kg.triples(keys)

    def global_(self, query: str, k: int = 3) -> list[Evidence]:
        if not self.ix.reports:
            return []
        sims = self.ix.report_vecs @ self._qvec(query)
        out = []
        for i in np.argsort(-sims)[:k]:
            r = self.ix.reports[i]
            out.append(Evidence(f"community:{r.community_id}", r.to_text(), float(sims[i]),
                                "global", None, r.entities[:10]))
        return out

    def search(self, query: str, mode: str = "hybrid", k: int = 6) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "vector":
            return RetrievalResult(query, mode, self.vector(query, k), [], [])
        if mode == "global":
            return RetrievalResult(query, mode, self.global_(query, k), [], [])
        local, linked, triples = self.local(query, k)
        if mode == "local":
            return RetrievalResult(query, mode, local, linked, triples)
        vec = self.vector(query, k)
        by_id = {e.id: e for e in vec + local}
        fused = rrf([[e.id for e in vec], [e.id for e in local]])
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        evidence = []
        for cid, score in ranked:
            e = by_id[cid]
            evidence.append(Evidence(e.id, e.text, score, "hybrid", e.doc_id, e.entities))
        return RetrievalResult(query, mode, evidence, linked, triples)
