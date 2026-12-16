# agentic-graphrag-mcp

**Graph RAG over any folder of documents, driven by a LangGraph agent and served over MCP so Claude Desktop, Cursor or any MCP client can use it as a tool.**

Plain vector RAG retrieves passages that *look like* the question. It struggles when the answer is spread across documents: *"Who approved the supplier of the batteries used in Project Kestrel?"* needs three hops (Kestrel → Halcyon packs → Voltara Cells → approved by Marcus Lindqvist), and no single passage contains them all. This project builds a knowledge graph with provenance, walks it, and lets an agent decide when it has enough evidence.

```mermaid
flowchart LR
  subgraph Indexing
    D[Docs .md/.txt] --> C[Chunks]
    C --> E1[Chunk embeddings]
    C --> X[Entity + relation extraction]
    X --> G[(Knowledge graph<br/>with chunk provenance)]
    G --> L[Louvain communities]
    L --> R[Community reports]
  end
  subgraph Agent [LangGraph agent]
    Q[Question] --> RT{route}
    RT -->|thematic| GL[global: community reports]
    RT -->|specific / multi-hop| HY[hybrid: vector ⊕ graph-local, RRF]
    GL --> GR{grade}
    HY --> GR
    GR -->|insufficient| RW[rewrite query] --> HY
    GR -->|sufficient| A[answer with citations] --> V[verify citations]
  end
  MCP[[MCP server: index_folder · search · explore_entity · ask]] --- Agent
```

## What's inside

| Piece | What it does |
|---|---|
| **Knowledge graph** (`graph.py`) | Entities and relations merged across chunks, every node and edge keeps the chunk ids it came from. |
| **Communities** (`communities.py`) | Louvain clustering + a report per community, for corpus-wide "what are the themes?" questions. |
| **Hybrid retrieval** (`retrieve.py`) | `vector`, `local` (entity linking → k-hop neighbourhood → chunks that mention or *connect* those entities), `global` (community reports), and `hybrid` (reciprocal-rank fusion). |
| **Agent** (`agent.py`) | LangGraph state machine: route → retrieve → grade → (rewrite → retrieve)* → answer → verify. Bounded loop, every step recorded in a trace. |
| **Citation check** | Drops citations to evidence that was never retrieved and flags answers with no valid citation. |
| **MCP server** (`server.py`) | `index_folder`, `index_stats`, `search`, `explore_entity`, `ask`, using the MCP Python SDK v2. |
| **Offline mode** | No keys? A hashing embedder + heuristic extractor run the whole pipeline. That's what the tests and CI use. |
| **Any model** | Any OpenAI-compatible endpoint: OpenAI, Ollama, vLLM, LM Studio. |

## Quickstart

```bash
git clone https://github.com/hetpatelofficial/agentic-graphrag-mcp && cd agentic-graphrag-mcp
pip install -e ".[dev]"

graphrag index examples/northwind          # builds .graphrag/
graphrag ask "Who approved the supplier of the battery packs used in Project Kestrel?" --trace
graphrag search "battery overheating" --mode local
```

Use a real model (recommended; offline mode is for tests and demos):

```bash
cp .env.example .env    # then edit
export LLM_BASE_URL=https://api.openai.com/v1 LLM_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
# or fully local with Ollama:
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1 EMBED_MODEL=nomic-embed-text
graphrag index ./my-docs
```

## Use it from Claude Desktop / Cursor (MCP)

Add to `claude_desktop_config.json` (or Cursor's MCP settings):

```json
{
  "mcpServers": {
    "graphrag": {
      "command": "graphrag",
      "args": ["serve"],
      "env": { "GRAPHRAG_INDEX_DIR": "/absolute/path/to/.graphrag",
               "LLM_BASE_URL": "https://api.openai.com/v1", "LLM_API_KEY": "sk-..." }
    }
  }
}
```

Then ask Claude: *"Index ~/notes with graphrag, then tell me which decisions depended on the Q3 vendor change."* Claude calls `index_folder`, then `ask`, and can drill in with `explore_entity`.

## Evaluation

`eval/run_eval.py` compares retrieval strategies on 10 multi-hop questions over the demo corpus. Numbers below are **offline mode** (hashing embedder, heuristic graph), reproduced with `python eval/run_eval.py 2`:

| strategy (k=2) | doc recall | full-chain hit | answer in evidence |
|---|---|---|---|
| vector | 0.60 | 0.40 | 0.70 |
| **graph-local** | **0.75** | **0.60** | 0.70 |
| hybrid (RRF) | 0.65 | 0.50 | 0.70 |

With a tight evidence budget, walking the graph retrieves the *whole* chain of facts more often than similarity search. At k=4 the demo corpus (6 short documents) is too small to separate the strategies, because almost everything gets retrieved. Run the script against your own corpus and model; that is the number that matters.

## Design decisions

- **Provenance over triples.** The graph decides *which chunks* to read; the LLM still reads source text. Triples alone lose nuance and can't be cited.
- **Chunks that connect entities score higher** than chunks that merely mention one, because a bridge sentence is usually the missing hop.
- **RRF instead of score mixing.** Cosine scores and graph-support scores live on different scales; rank fusion avoids tuning weights.
- **Bounded agent loop.** At most `max_attempts` rewrites, and every step is written to `trace`, so behaviour is debuggable.
- **Citations are verified, not trusted.** The verifier removes ids that were never retrieved.
- **Graceful degradation.** Every LLM step has a deterministic fallback, so a bad JSON reply never kills an indexing run.

More detail in [ARCHITECTURE.md](ARCHITECTURE.md).

## Limitations / next steps

- Offline extraction is heuristic (proper nouns + co-occurrence). Use an LLM for typed relations.
- Entity resolution is name normalisation only. Embedding-based alias merging is next.
- The graph is in memory (networkx). For large corpora, swap in Neo4j or Kùzu behind the same `KnowledgeGraph` interface.
- Eval set is small and synthetic. Bring your own questions.

## Development

```bash
pip install -e ".[dev]"
pytest -q          # 22 tests, run fully offline
make demo          # index + ask the demo questions
```

The `examples/northwind` corpus describes a **fictional** company written for this repo.

MIT licensed.
