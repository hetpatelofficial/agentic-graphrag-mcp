# Architecture

A walkthrough of how a question becomes a cited answer, and why each piece exists.

## 1. Indexing (`index.py`)

```
load_corpus → chunk_document → embed chunks
           → extract (entities, relations) per chunk → KnowledgeGraph.add_extraction
           → louvain communities → community reports → embed reports, embed entity names
```

**Chunking** (`ingest.py`) packs paragraphs up to `max_words` with a word overlap, so a fact that straddles a boundary still lands in one chunk. Markdown headings become their own sentence; otherwise "Incident Log" fuses with the next line and becomes a fake entity.

**Extraction** (`extract.py`) returns typed entities and labelled relations. The LLM version asks for strict JSON and drops relations whose endpoints are not declared entities, which is a cheap guard against hallucinated edges. If a reply fails to parse, that chunk falls back to the heuristic extractor instead of failing the run.

**Graph** (`graph.py`) keys nodes by a normalised name (case-folded, leading article removed) and keeps the longest surface form for display. Each node and edge stores the set of chunk ids it was seen in. Edge `weight` counts how many times the relation was observed.

**Communities** (`communities.py`) use Louvain modularity clustering (seeded, so it is deterministic). Each community gets a report: an LLM-written summary when a model is configured, otherwise its most central entities and strongest relations.

## 2. Retrieval (`retrieve.py`)

| mode | how | good for |
|---|---|---|
| vector | cosine similarity over chunk embeddings | paraphrase-heavy lookups |
| local | link entities in the query → expand 1 hop → score chunks by graph support (mentions + 2× for edges between relevant entities) blended 50/50 with similarity | multi-hop questions about named things |
| global | similarity over community reports | "themes / overview / risks across the corpus" |
| hybrid | reciprocal-rank fusion of vector and local | default for specific questions |

**Entity linking** takes exact mentions first (longest first, so "Voltara Cells" wins over "Voltara") and then the nearest entity names by embedding.

**Why RRF:** cosine scores and graph-support scores are on different scales. Fusing *ranks* avoids hand-tuned weights and is robust when one list is empty.

## 3. The agent (`agent.py`)

A LangGraph `StateGraph` over a typed state (`AgentState`):

```
route → retrieve → grade ─sufficient→ answer → verify → END
            ↑         └─insufficient→ rewrite ┘ (max_attempts)
```

- **route**: regex for thematic phrasing (or the LLM) picks `global` vs `hybrid`.
- **grade**: offline it measures how many question terms the evidence covers. With an LLM it asks for `{"sufficient", "missing"}`. For global mode, retrieved community reports count as sufficient.
- **rewrite**: expands the query with what is missing plus linked entities, and switches global to hybrid for the second pass.
- **answer**: with an LLM, the prompt forces `[id]` citations and "only use the evidence". Offline, an extractive answer picks sentences by **IDF-weighted greedy coverage** of the question's terms and breaks ties by shared proper nouns. That combination naturally assembles a chain like Kestrel → Halcyon → Voltara → approved by Marcus.
- **verify**: strips citations to ids that were never retrieved and flags answers with no valid citation.

If `langgraph` isn't importable, `run()` executes the same node functions in a plain loop, so the logic is identical and testable either way.

## 4. MCP server (`server.py`)

Built on the MCP Python SDK v2 (`MCPServer`, the successor of FastMCP). Tools return plain dicts, so clients get structured JSON. The index is loaded from `GRAPHRAG_INDEX_DIR` at startup and replaced by `index_folder`.

## 5. Testing

`tests/` runs entirely offline against the fictional Northwind corpus. It covers chunking, graph merging and provenance, serialization round-trips, every retrieval mode, the agent's routing, its bounded rewrite loop, the citation verifier (with a scripted fake LLM that hallucinates a citation), and the MCP tools called in-process.

## 6. Where it would go next

- Embedding-based entity resolution (merge "Voltara" and "Voltara Cells Ltd").
- A graph database (Neo4j or Kùzu) behind the same `KnowledgeGraph` interface.
- LLM-judged answer correctness in `eval/`, alongside retrieval metrics.
- Incremental indexing (hash chunks; only re-extract changed ones).
