"""Community reports: one short summary per graph community.

These power "global" questions ("what are the main themes?", "summarize the risks")
that no single chunk answers. With an LLM, each community gets a written report;
offline, the report is built from its most central entities and strongest relations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import networkx as nx

from .graph import KnowledgeGraph
from .llm import ChatModel, parse_json


@dataclass
class CommunityReport:
    community_id: int
    title: str
    summary: str
    entities: list[str]
    chunk_ids: list[str]

    def to_text(self) -> str:
        return f"{self.title}\n{self.summary}\nKey entities: {', '.join(self.entities[:12])}"

    def to_dict(self) -> dict:
        return asdict(self)


REPORT_PROMPT = """You write a report on one community of a knowledge graph.
Given its entities and relations, return JSON {"title": str, "summary": str}.
The title names the community's theme in <= 8 words. The summary is 3-5 sentences,
states only what the relations support, and mentions the most central entities."""


def build_reports(kg: KnowledgeGraph, llm: ChatModel | None = None, min_size: int = 2,
                  max_entities: int = 25) -> list[CommunityReport]:
    reports = []
    for cid, members in enumerate(kg.communities()):
        if len(members) < min_size:
            continue
        sub = kg.g.subgraph(members)
        centrality = nx.degree_centrality(sub) if len(members) > 1 else {members[0]: 1.0}
        ranked = sorted(members, key=lambda k: (-centrality[k], k))[:max_entities]
        names = [kg.g.nodes[k]["name"] for k in ranked]
        triples = kg.triples(set(ranked), limit=40)
        chunk_ids = sorted({c for k in ranked for c in kg.g.nodes[k]["chunks"]})

        title, summary = _heuristic_report(names, triples)
        if llm is not None:
            facts = "\n".join(f"- {t['source']} --{t['relation']}--> {t['target']}" for t in triples)
            descs = "\n".join(f"- {kg.g.nodes[k]['name']}: {'; '.join(kg.g.nodes[k]['descriptions'][:2])}"
                              for k in ranked[:15])
            try:
                data = parse_json(llm.complete(REPORT_PROMPT,
                                               f"Entities:\n{descs}\n\nRelations:\n{facts}",
                                               json_mode=True))
                title, summary = data.get("title", title), data.get("summary", summary)
            except (ValueError, KeyError):
                pass
        reports.append(CommunityReport(cid, title, summary, names, chunk_ids))
    return reports


def _heuristic_report(names: list[str], triples: list[dict]) -> tuple[str, str]:
    title = " / ".join(names[:3])
    rel_lines = [f"{t['source']} {t['relation'].replace('_', ' ')} {t['target']}" for t in triples[:6]]
    summary = (f"Cluster centred on {', '.join(names[:5])}. "
               + ("Key links: " + "; ".join(rel_lines) + "." if rel_lines else ""))
    return title, summary
