import pytest

from graphrag_agent.index import GraphRAGIndex
from graphrag_agent.retrieve import Retriever, rrf


def test_rrf_rewards_items_ranked_by_both():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert scores["a"] > scores["c"] and scores["b"] > scores["d"]


def test_entity_linking_finds_exact_mentions(index, embedder):
    linked = Retriever(index, embedder).link_entities("Which supplier makes the Halcyon packs?")
    assert "Halcyon" in linked


def test_local_search_crosses_documents(index, embedder):
    """Multi-hop: Kestrel -> Halcyon -> Voltara Cells -> approved by Marcus Lindqvist."""
    res = Retriever(index, embedder).search(
        "Who approved the supplier of the battery packs used in Project Kestrel?", mode="local", k=8)
    docs = {e.doc_id for e in res.evidence}
    assert {"project-kestrel", "suppliers"} <= docs
    assert res.triples, "local search should return graph facts"


def test_global_search_returns_community_reports(index, embedder):
    res = Retriever(index, embedder).search("What are the main themes across the company?",
                                            mode="global", k=2)
    assert res.evidence and all(e.id.startswith("community:") for e in res.evidence)


def test_hybrid_returns_unique_ids(index, embedder):
    res = Retriever(index, embedder).search("battery overheating incident", mode="hybrid", k=6)
    ids = [e.id for e in res.evidence]
    assert len(ids) == len(set(ids)) and ids


def test_bad_mode_raises(index, embedder):
    with pytest.raises(ValueError):
        Retriever(index, embedder).search("x", mode="nope")


def test_save_and_load(index, embedder, tmp_path):
    index.save(tmp_path)
    loaded = GraphRAGIndex.load(tmp_path)
    assert loaded.meta == index.meta
    a = Retriever(index, embedder).search("Lumen vision model", mode="hybrid")
    b = Retriever(loaded, embedder).search("Lumen vision model", mode="hybrid")
    assert [e.id for e in a.evidence] == [e.id for e in b.evidence]
