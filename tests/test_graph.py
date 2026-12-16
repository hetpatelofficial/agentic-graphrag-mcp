from graphrag_agent.extract import Entity, Extraction, HeuristicExtractor, Relation
from graphrag_agent.graph import KnowledgeGraph, entity_key
from graphrag_agent.ingest import Chunk


def test_entity_key_normalises_case_articles_and_space():
    assert entity_key("The  Voltara   Cells") == entity_key("voltara cells")


def test_merge_keeps_provenance_and_longest_name():
    kg = KnowledgeGraph()
    kg.add_extraction("a#0", Extraction([Entity("Voltara"), Entity("Porto")],
                                        [Relation("Voltara", "Porto", "based_in")]))
    kg.add_extraction("b#0", Extraction([Entity("voltara"), Entity("Porto")],
                                        [Relation("voltara", "porto", "based_in")]))
    node = kg.node("Voltara")
    assert node["chunks"] == ["a#0", "b#0"]
    assert kg.g.edges[entity_key("voltara"), entity_key("porto")]["weight"] == 2


def test_relations_to_unknown_entities_are_ignored():
    kg = KnowledgeGraph()
    kg.add_extraction("a#0", Extraction([Entity("A1")], [Relation("A1", "Ghost")]))
    assert kg.g.number_of_edges() == 0


def test_heuristic_extractor_finds_multiword_names():
    ex = HeuristicExtractor()(Chunk("x#0", "x", "Halcyon packs are made by Voltara Cells in Porto.", 0))
    names = {e.name for e in ex.entities}
    assert {"Halcyon", "Voltara Cells", "Porto"} <= names
    assert any(r.source == "Halcyon" and r.target == "Voltara Cells" for r in ex.relations)


def test_round_trip_serialisation(index):
    kg2 = KnowledgeGraph.from_dict(index.kg.to_dict())
    assert kg2.g.number_of_nodes() == index.kg.g.number_of_nodes()
    assert kg2.g.number_of_edges() == index.kg.g.number_of_edges()


def test_index_has_graph_and_communities(index):
    assert index.meta["entities"] > 20
    assert index.meta["communities"] >= 2
    assert "Voltara Cells" in index.kg
