"""Command line: graphrag index | stats | search | ask | serve."""

from __future__ import annotations

import argparse
import json
import sys

from .config import Settings
from .index import GraphRAGIndex
from .llm import build_backends
from .retrieve import MODES, Retriever


def _progress(i: int, n: int) -> None:
    if i == n or i % 10 == 0:
        print(f"\r  extracting graph: {i}/{n} chunks", end="", file=sys.stderr, flush=True)
    if i == n:
        print(file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="graphrag", description=__doc__)
    p.add_argument("--index-dir", default=None, help="where the index lives (default .graphrag)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index", help="build an index from a folder of documents")
    s.add_argument("folder")
    sub.add_parser("stats", help="show index statistics")
    s = sub.add_parser("search", help="raw retrieval")
    s.add_argument("query")
    s.add_argument("--mode", choices=MODES, default="hybrid")
    s.add_argument("-k", type=int, default=6)
    s = sub.add_parser("ask", help="answer a question with the agent")
    s.add_argument("question")
    s.add_argument("--trace", action="store_true")
    sub.add_parser("serve", help="run the MCP server over stdio")
    args = p.parse_args(argv)

    settings = Settings.from_env()
    if args.index_dir:
        settings = Settings(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                            settings.embed_model, args.index_dir)

    if args.cmd == "serve":
        from .server import create_server
        create_server(settings).run()
        return 0

    llm, embedder = build_backends(settings)
    if args.cmd == "index":
        ix = GraphRAGIndex.build(args.folder, embedder, llm, progress=_progress)
        ix.save(settings.index_dir)
        print(json.dumps(ix.meta, indent=2))
        return 0

    ix = GraphRAGIndex.load(settings.index_dir)
    if args.cmd == "stats":
        print(json.dumps(ix.meta, indent=2))
    elif args.cmd == "search":
        res = Retriever(ix, embedder).search(args.query, mode=args.mode, k=args.k)
        if res.linked_entities:
            print(f"linked entities: {', '.join(res.linked_entities)}\n")
        for e in res.evidence:
            print(f"[{e.id}] ({e.source}, {e.score:.3f})\n  {e.text[:300]}\n")
    elif args.cmd == "ask":
        from .agent import GraphRAGAgent
        agent = GraphRAGAgent(Retriever(ix, embedder), llm)
        out = agent.run(args.question)
        print(out["answer"])
        if args.trace:
            print("\n--- trace ---")
            for line in out.get("trace", []):
                print(" ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
