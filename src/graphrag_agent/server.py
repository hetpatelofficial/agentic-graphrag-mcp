"""MCP server: exposes the Graph RAG index and agent as tools.

Run `graphrag serve` (stdio) and register it in Claude Desktop, Cursor or any MCP client.
Tools:
  index_folder(path)          build/replace the index from a folder of .md/.txt/.rst files
  index_stats()               what is indexed
  search(query, mode, k)      raw retrieval (vector | local | global | hybrid) with evidence ids
  explore_entity(name, hops)  an entity, its neighbours and the relations between them
  ask(question)               run the LangGraph agent; returns a cited answer and its trace
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .agent import GraphRAGAgent
from .config import Settings
from .index import GraphRAGIndex
from .llm import build_backends
from .retrieve import MODES, Retriever


class _State:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm, self.embedder = build_backends(settings)
        self.index: GraphRAGIndex | None = None
        try:
            self.index = GraphRAGIndex.load(settings.index_dir)
        except FileNotFoundError:
            pass

    def require(self) -> GraphRAGIndex:
        if self.index is None:
            raise ValueError("No index loaded. Call index_folder(path) first.")
        return self.index


def create_server(settings: Settings | None = None) -> MCPServer:
    st = _State(settings or Settings.from_env())
    server = MCPServer(
        "agentic-graphrag",
        instructions=("Graph RAG over a local document folder. Use `ask` for questions that "
                      "need an answer with citations, `search` to inspect raw evidence, and "
                      "`explore_entity` to walk the knowledge graph."),
    )

    @server.tool()
    def index_folder(path: str) -> dict:
        """Build the Graph RAG index from a folder of .md/.txt/.rst files and save it."""
        st.index = GraphRAGIndex.build(path, st.embedder, st.llm)
        st.index.save(st.settings.index_dir)
        return st.index.meta

    @server.tool()
    def index_stats() -> dict:
        """Counts of documents, chunks, entities, relations and communities in the index."""
        return st.require().meta

    @server.tool()
    def search(query: str, mode: str = "hybrid", k: int = 6) -> dict:
        """Retrieve evidence. mode: vector | local | global | hybrid."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        res = Retriever(st.require(), st.embedder).search(query, mode=mode, k=k)
        return {"mode": res.mode, "linked_entities": res.linked_entities,
                "graph_facts": res.triples[:15],
                "evidence": [{"id": e.id, "score": round(e.score, 4), "doc": e.doc_id,
                              "entities": e.entities, "text": e.text[:1200]} for e in res.evidence]}

    @server.tool()
    def explore_entity(name: str, hops: int = 1) -> dict:
        """Look up an entity and return its neighbourhood in the knowledge graph."""
        ix = st.require()
        if name not in ix.kg:
            linked = Retriever(ix, st.embedder).link_entities(name, top_k=1)
            if not linked:
                return {"found": False, "suggestions": []}
            name = linked[0]
        keys = ix.kg.neighborhood([name], hops=max(1, min(hops, 3)))
        return {"found": True, "entity": ix.kg.node(name),
                "neighbours": sorted(ix.kg.g.nodes[k]["name"] for k in keys
                                     if k != ix.kg.node(name)["key"]),
                "relations": ix.kg.triples(keys, limit=40)}

    @server.tool()
    def ask(question: str) -> dict:
        """Answer a question with the Graph RAG agent. Returns answer, citations and trace."""
        agent = GraphRAGAgent(Retriever(st.require(), st.embedder), st.llm)
        out = agent.run(question)
        return {"answer": out.get("answer", ""), "citations": out.get("citations", []),
                "supported": out.get("supported", False), "mode": out.get("mode"),
                "trace": out.get("trace", [])}

    return server


def main() -> None:
    create_server().run()  # stdio transport
