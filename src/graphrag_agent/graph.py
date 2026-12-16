"""Knowledge graph built from extractions, with provenance and communities.

Every node and edge remembers which chunks it came from. That provenance is what lets
retrieval hand the LLM the *source text* behind a graph hop instead of a bare triple,
and lets the agent cite where each claim came from.
"""

from __future__ import annotations

import re
from collections import Counter

import networkx as nx

from .extract import Extraction

_ARTICLE = re.compile(r"^(the|a|an)\s+", re.I)


def entity_key(name: str) -> str:
    """Canonical node key: case-folded, leading article dropped, whitespace collapsed."""
    name = _ARTICLE.sub("", name.strip())
    return re.sub(r"\s+", " ", name).casefold()


class KnowledgeGraph:
    def __init__(self) -> None:
        self.g = nx.Graph()

    # ---------- building ----------
    def add_extraction(self, chunk_id: str, ex: Extraction) -> None:
        for e in ex.entities:
            k = entity_key(e.name)
            if not k:
                continue
            if k not in self.g:
                self.g.add_node(k, name=e.name, types=Counter(), descriptions=[], chunks=set())
            node = self.g.nodes[k]
            if len(e.name) > len(node["name"]):  # keep the most complete surface form
                node["name"] = e.name
            node["types"][e.type] += 1
            if e.description and e.description not in node["descriptions"]:
                node["descriptions"].append(e.description)
            node["chunks"].add(chunk_id)
        for r in ex.relations:
            a, b = entity_key(r.source), entity_key(r.target)
            if not a or not b or a == b or a not in self.g or b not in self.g:
                continue
            if not self.g.has_edge(a, b):
                self.g.add_edge(a, b, relations=[], chunks=set(), weight=0)
            edge = self.g.edges[a, b]
            edge["relations"].append({"source": a, "target": b, "relation": r.relation,
                                      "description": r.description, "chunk": chunk_id})
            edge["chunks"].add(chunk_id)
            edge["weight"] += 1

    # ---------- queries ----------
    def __contains__(self, name: str) -> bool:
        return entity_key(name) in self.g

    def names(self) -> list[str]:
        return [self.g.nodes[k]["name"] for k in self.g.nodes]

    def node(self, name: str) -> dict:
        k = entity_key(name)
        d = self.g.nodes[k]
        return {"key": k, "name": d["name"], "type": d["types"].most_common(1)[0][0],
                "descriptions": d["descriptions"][:5], "chunks": sorted(d["chunks"]),
                "degree": self.g.degree(k)}

    def neighborhood(self, names: list[str], hops: int = 1, max_nodes: int = 40) -> set[str]:
        """Breadth-first expansion from seed entities, strongest edges first."""
        frontier = {entity_key(n) for n in names if entity_key(n) in self.g}
        seen = set(frontier)
        for _ in range(hops):
            nxt: list[tuple[int, str]] = []
            for k in frontier:
                for nb in self.g.neighbors(k):
                    if nb not in seen:
                        nxt.append((self.g.edges[k, nb]["weight"], nb))
            nxt.sort(reverse=True)
            frontier = set()
            for _, nb in nxt:
                if len(seen) >= max_nodes:
                    break
                if nb not in seen:
                    seen.add(nb)
                    frontier.add(nb)
        return seen

    def triples(self, keys: set[str], limit: int = 30) -> list[dict]:
        sub = self.g.subgraph(keys)
        edges = sorted(sub.edges(data=True), key=lambda e: -e[2]["weight"])
        out = []
        for a, b, d in edges:
            for rel in d["relations"][:2]:
                out.append({"source": self.g.nodes[rel["source"]]["name"],
                            "relation": rel["relation"],
                            "target": self.g.nodes[rel["target"]]["name"], "chunk": rel["chunk"]})
                if len(out) >= limit:
                    return out
        return out

    def chunks_for(self, keys: set[str]) -> Counter:
        """How strongly each chunk is supported by the given entities and the edges between them."""
        c: Counter = Counter()
        for k in keys:
            for ch in self.g.nodes[k]["chunks"]:
                c[ch] += 1
        for a, b, d in self.g.subgraph(keys).edges(data=True):
            for ch in d["chunks"]:
                c[ch] += 2  # a chunk that *connects* two relevant entities is worth more
        return c

    # ---------- communities ----------
    def communities(self, seed: int = 42, resolution: float = 1.0) -> list[list[str]]:
        if self.g.number_of_nodes() == 0:
            return []
        comms = nx.community.louvain_communities(self.g, weight="weight", seed=seed,
                                                 resolution=resolution)
        return sorted((sorted(c) for c in comms), key=lambda c: (-len(c), c[0]))

    # ---------- persistence ----------
    def to_dict(self) -> dict:
        nodes = [{"key": k, "name": d["name"], "types": dict(d["types"]),
                  "descriptions": d["descriptions"], "chunks": sorted(d["chunks"])}
                 for k, d in self.g.nodes(data=True)]
        edges = [{"a": a, "b": b, "relations": d["relations"], "chunks": sorted(d["chunks"]),
                  "weight": d["weight"]} for a, b, d in self.g.edges(data=True)]
        return {"nodes": nodes, "edges": edges}

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeGraph":
        kg = cls()
        for n in data["nodes"]:
            kg.g.add_node(n["key"], name=n["name"], types=Counter(n["types"]),
                          descriptions=list(n["descriptions"]), chunks=set(n["chunks"]))
        for e in data["edges"]:
            kg.g.add_edge(e["a"], e["b"], relations=list(e["relations"]), chunks=set(e["chunks"]),
                          weight=e["weight"])
        return kg
