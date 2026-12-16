import json

from graphrag_agent.agent import GraphRAGAgent
from graphrag_agent.retrieve import Retriever


class ScriptedLLM:
    """Stands in for a chat model; answers by system-prompt keyword."""

    def __init__(self, answer: str):
        self._answer = answer
        self.calls = []

    def complete(self, system, user, *, json_mode=False):
        self.calls.append(system[:30])
        if "Classify" in system:
            return json.dumps({"mode": "hybrid"})
        if "Decide if" in system:
            return json.dumps({"sufficient": True, "missing": ""})
        return self._answer


def test_offline_agent_answers_with_valid_citations(index, embedder):
    agent = GraphRAGAgent(Retriever(index, embedder), llm=None)
    out = agent.run("Who approved Voltara Cells as a supplier?")
    assert "Marcus Lindqvist" in out["answer"]
    assert out["supported"] and out["citations"]
    ids = {e.id for e in out["evidence"]}
    assert set(out["citations"]) <= ids


def test_global_questions_are_routed_to_communities(index, embedder):
    agent = GraphRAGAgent(Retriever(index, embedder), llm=None)
    out = agent.run("Give me an overview of the main themes")
    assert out["trace"][0] == "route -> global"


def test_rewrite_loop_is_bounded(index, embedder):
    agent = GraphRAGAgent(Retriever(index, embedder), llm=None, max_attempts=2,
                          coverage_threshold=1.01)  # impossible to satisfy
    out = agent.run("What colour is the Kestrel arm painted?")
    assert out["attempts"] == 2
    assert sum(1 for t in out["trace"] if t.startswith("retrieve")) == 3


def test_verify_drops_hallucinated_citations(index, embedder):
    llm = ScriptedLLM("Marcus Lindqvist approved it [suppliers#0]. Also [made-up#9].")
    agent = GraphRAGAgent(Retriever(index, embedder), llm=llm)
    out = agent.run("Who approved Voltara Cells?")
    assert "made-up#9" not in out["answer"]
    assert "made-up#9" not in out["citations"]
