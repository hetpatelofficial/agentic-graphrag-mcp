"""A LangGraph research agent over the Graph RAG index.

    START -> route -> retrieve -> grade --sufficient--> answer -> verify -> END
                         ^          |
                         |      insufficient
                         +-- rewrite <-+   (bounded by max_attempts)

- route:    pick a retrieval mode (global for thematic questions, hybrid otherwise)
- retrieve: run the retriever, merge new evidence with what we already have
- grade:    decide whether the evidence covers the question
- rewrite:  expand the query with linked entities / what is missing, then retrieve again
- answer:   write an answer that cites evidence ids like [doc#2]
- verify:   drop citations that don't exist in the evidence; flag unsupported answers

Every node works with or without an LLM. Without one, routing and grading are heuristic
and the answer is extractive, so the full loop is testable offline. If LangGraph is not
installed, `run()` executes the same node functions in a plain Python loop.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from .llm import ChatModel, parse_json
from .retrieve import Evidence, Retriever

GLOBAL_HINTS = re.compile(
    r"\b(overall|overview|main (themes?|topics?|ideas?)|summari[sz]e|big picture|across|"
    r"in general|key (themes?|risks?|takeaways?)|what are the .*(themes|risks|trends))\b", re.I)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("""a an the of to in on for and or is are was were be been by with what who which
when where why how does do did that this these those it its as at from into about than then
there their they them can could should would will just not no yes if any all""".split())
_CITE = re.compile(r"\[([^\[\]]+?)\]")


class AgentState(TypedDict, total=False):
    question: str
    mode: str
    queries: list[str]
    evidence: list[Evidence]
    linked_entities: list[str]
    triples: list[dict]
    attempts: int
    sufficient: bool
    missing: str
    answer: str
    citations: list[str]
    supported: bool
    trace: list[str]


def _stem(w: str) -> str:
    """Crude but effective prefix stem: drop a plural 's', keep the first 6 letters.

    approve/approved -> approv, supplier/supplies -> suppli, packs/pack -> pack.
    """
    if w.endswith("s") and len(w) > 4:
        w = w[:-1]
    return w[:6]


_CAP = re.compile(r"\b[A-Z][a-zA-Z0-9\-]+")


def _entities(sentence: str) -> set[str]:
    """Proper-noun tokens, used to prefer sentences that bridge to what is already picked."""
    toks = _CAP.findall(sentence)
    return {t for t in toks if t.lower() not in _STOP}


def _terms(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


class GraphRAGAgent:
    def __init__(self, retriever: Retriever, llm: ChatModel | None = None, k: int = 6,
                 max_attempts: int = 2, coverage_threshold: float = 0.6):
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.max_attempts = max_attempts
        self.coverage_threshold = coverage_threshold
        self._graph = self._compile()

    # ---------------- nodes ----------------
    def route(self, s: AgentState) -> AgentState:
        q = s["question"]
        mode = "global" if GLOBAL_HINTS.search(q) else "hybrid"
        if self.llm is not None:
            try:
                data = parse_json(self.llm.complete(
                    "Classify the question for a Graph RAG system. Return JSON "
                    '{"mode": "global"|"hybrid"}. Use global for corpus-wide themes, '
                    "summaries or comparisons across many documents; hybrid for specific facts "
                    "or multi-hop questions about named things.", q, json_mode=True))
                if data.get("mode") in ("global", "hybrid"):
                    mode = data["mode"]
            except (ValueError, KeyError):
                pass
        return {"mode": mode, "queries": [q], "evidence": [], "attempts": 0,
                "trace": [f"route -> {mode}"]}

    def retrieve(self, s: AgentState) -> AgentState:
        query = s["queries"][-1]
        res = self.retriever.search(query, mode=s["mode"], k=self.k)
        have = {e.id for e in s.get("evidence", [])}
        merged = list(s.get("evidence", [])) + [e for e in res.evidence if e.id not in have]
        linked = list(dict.fromkeys(s.get("linked_entities", []) + res.linked_entities))
        triples = s.get("triples", []) + [t for t in res.triples if t not in s.get("triples", [])]
        return {"evidence": merged, "linked_entities": linked, "triples": triples[:40],
                "trace": s["trace"] + [f"retrieve[{s['mode']}] '{query[:60]}' -> "
                                       f"{len(res.evidence)} hits, {len(merged)} total"]}

    def grade(self, s: AgentState) -> AgentState:
        q_terms = _terms(s["question"])
        ev_terms = set().union(*(_terms(e.text) for e in s["evidence"])) if s["evidence"] else set()
        coverage = len(q_terms & ev_terms) / max(1, len(q_terms))
        sufficient = bool(s["evidence"]) and coverage >= self.coverage_threshold
        if s.get("mode") == "global" and any(e.source == "global" for e in s["evidence"]):
            sufficient = True  # community reports answer thematic questions; term overlap misleads
        missing = ", ".join(sorted(q_terms - ev_terms))
        if self.llm is not None and s["evidence"]:
            try:
                data = parse_json(self.llm.complete(
                    "Decide if the evidence is enough to answer the question. Return JSON "
                    '{"sufficient": bool, "missing": "what is still unknown, short"}.',
                    f"Question: {s['question']}\n\nEvidence:\n{self._format(s['evidence'])}",
                    json_mode=True))
                sufficient = bool(data.get("sufficient", sufficient))
                missing = data.get("missing", missing) or missing
            except (ValueError, KeyError):
                pass
        return {"sufficient": sufficient, "missing": missing,
                "trace": s["trace"] + [f"grade -> coverage={coverage:.2f}, sufficient={sufficient}"]}

    def rewrite(self, s: AgentState) -> AgentState:
        base = s["question"]
        extra = " ".join(s.get("linked_entities", [])[:5])
        new_q = f"{base} {s.get('missing', '')} {extra}".strip()
        mode = "hybrid" if s["mode"] == "global" else s["mode"]
        if self.llm is not None:
            try:
                new_q = self.llm.complete(
                    "Rewrite the search query to find the missing information. Return only the "
                    "query, max 25 words.",
                    f"Question: {base}\nMissing: {s.get('missing', '')}\n"
                    f"Known entities: {extra}").strip() or new_q
            except Exception:  # noqa: BLE001 - a failed rewrite should not kill the run
                pass
        return {"queries": s["queries"] + [new_q], "attempts": s.get("attempts", 0) + 1,
                "mode": mode, "trace": s["trace"] + [f"rewrite -> '{new_q[:80]}'"]}

    def answer(self, s: AgentState) -> AgentState:
        ev = s["evidence"][: self.k * 2]
        if not ev:
            return {"answer": "I could not find anything in the corpus about this.",
                    "trace": s["trace"] + ["answer -> no evidence"]}
        if self.llm is None and s.get("mode") == "global":
            reports = [e for e in ev if e.source == "global"][:3]
            if reports:
                return {"answer": "\n".join(f"- {e.text.splitlines()[1] if len(e.text.splitlines()) > 1 else e.text} [{e.id}]"
                                            for e in reports),
                        "trace": s["trace"] + ["answer (community reports)"]}
        if self.llm is not None:
            text = self.llm.complete(
                "Answer the question using ONLY the evidence. Cite every factual sentence with "
                "the evidence id in square brackets, e.g. [doc#2]. If the evidence does not "
                "answer it, say so plainly. Be concise.",
                f"Question: {s['question']}\n\nEvidence:\n{self._format(ev)}\n\n"
                f"Graph facts:\n" + "\n".join(f"- {t['source']} {t['relation']} {t['target']}"
                                              for t in s.get("triples", [])[:15]))
        else:
            text = self._extractive(s["question"], ev)
        return {"answer": text, "trace": s["trace"] + ["answer"]}

    def verify(self, s: AgentState) -> AgentState:
        valid = {e.id for e in s["evidence"]}
        cited = list(dict.fromkeys(m.strip() for m in _CITE.findall(s.get("answer", ""))))
        good = [c for c in cited if c in valid]
        bad = [c for c in cited if c not in valid]
        answer = s.get("answer", "")
        for b in bad:
            answer = answer.replace(f"[{b}]", "")
        supported = bool(good)
        if not supported and s["evidence"]:
            answer += "\n\n(Unverified: the answer does not cite any retrieved evidence.)"
        return {"answer": answer.strip(), "citations": good, "supported": supported,
                "trace": s["trace"] + [f"verify -> {len(good)} valid, {len(bad)} dropped"]}

    # ---------------- helpers ----------------
    @staticmethod
    def _format(evidence: list[Evidence]) -> str:
        return "\n\n".join(f"[{e.id}] {e.text[:900]}" for e in evidence)

    @staticmethod
    def _extractive(question: str, evidence: list[Evidence], n: int = 4) -> str:
        """Offline answer: greedy set cover of the question's terms over evidence sentences.

        Picking the sentence that adds the most *new* question terms each round (rather than the
        highest raw overlap) naturally assembles multi-hop chains: one sentence for each link.
        Ties go to sentences that share an entity with what is already picked (the bridge).
        """
        q = _terms(question)
        sents = []
        for e in evidence:
            for sent in re.split(r"(?<=[.!?])\s+", e.text):
                if len(sent.split()) < 5:  # headings and fragments are not answers
                    continue
                t = _terms(sent)
                if t & q:
                    sents.append((sent.strip(), e.id, e.score, t, _entities(sent)))
        # IDF over candidate sentences: rare question terms ("approved") matter more than
        # common ones ("project") when deciding which sentence adds the most information.
        import math
        df: dict[str, int] = {}
        for x in sents:
            for t in x[3] & q:
                df[t] = df.get(t, 0) + 1
        idf = {t: math.log(1 + len(sents) / c) for t, c in df.items()}
        picked: list[tuple] = []
        covered: set[str] = set()
        while sents and len(picked) < n:
            picked_ents = set().union(*(p[4] for p in picked)) if picked else set()
            best = max(sents, key=lambda x: (round(sum(idf[t] for t in (x[3] & q) - covered), 3),
                                             len(x[4] & picked_ents), x[2]))
            if not (best[3] & q) - covered and picked:
                break
            picked.append(best)
            covered |= best[3] & q
            sents = [x for x in sents if x[0] != best[0]]
        if not picked:
            return f"{evidence[0].text[:300]} [{evidence[0].id}]"
        return " ".join(f"{p[0]} [{p[1]}]" for p in picked)

    def _after_grade(self, s: AgentState) -> str:
        if s.get("sufficient") or s.get("attempts", 0) >= self.max_attempts:
            return "answer"
        return "rewrite"

    # ---------------- orchestration ----------------
    def _compile(self) -> Any:
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError:
            return None
        g = StateGraph(AgentState)
        # Node names must not collide with state keys (LangGraph forbids e.g. a node "answer"
        # when the state also has an "answer" field), hence the -er names.
        nodes = {"router": self.route, "retriever": self.retrieve, "grader": self.grade,
                 "rewriter": self.rewrite, "responder": self.answer, "verifier": self.verify}
        for name, fn in nodes.items():
            g.add_node(name, fn)
        g.add_edge(START, "router")
        g.add_edge("router", "retriever")
        g.add_edge("retriever", "grader")
        g.add_conditional_edges("grader", self._after_grade,
                                {"answer": "responder", "rewrite": "rewriter"})
        g.add_edge("rewriter", "retriever")
        g.add_edge("responder", "verifier")
        g.add_edge("verifier", END)
        return g.compile()

    @property
    def uses_langgraph(self) -> bool:
        return self._graph is not None

    def run(self, question: str) -> AgentState:
        if self._graph is not None:
            return self._graph.invoke({"question": question})
        state: AgentState = {"question": question}
        state.update(self.route(state))
        while True:
            state.update(self.retrieve(state))
            state.update(self.grade(state))
            if self._after_grade(state) == "answer":
                break
            state.update(self.rewrite(state))
        state.update(self.answer(state))
        state.update(self.verify(state))
        return state
