"""Compare retrieval strategies on multi-hop questions.

Metrics (per strategy, top-k evidence):
  doc_recall    share of gold documents that appear in the retrieved evidence
  chain_hit     share of questions where *all* gold documents were retrieved
  answer_hit    share of questions whose gold answer string appears in the evidence text

Usage:
  python eval/run_eval.py                       # offline (hashing embedder, heuristic graph)
  LLM_BASE_URL=... python eval/run_eval.py      # with your model + embeddings
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphrag_agent.config import Settings  # noqa: E402
from graphrag_agent.index import GraphRAGIndex  # noqa: E402
from graphrag_agent.llm import build_backends  # noqa: E402
from graphrag_agent.retrieve import Retriever  # noqa: E402


def main(k: int = 4) -> None:
    settings = Settings.from_env()
    llm, embedder = build_backends(settings)
    index = GraphRAGIndex.build(ROOT / "examples" / "northwind", embedder, llm)
    retriever = Retriever(index, embedder)
    qa = [json.loads(line) for line in (ROOT / "eval" / "northwind_qa.jsonl").read_text().splitlines()
          if line.strip()]

    print(f"backend: {'online' if settings.online else 'offline'} | k={k} | questions={len(qa)}\n")
    print(f"{'strategy':<10}{'doc_recall':>12}{'chain_hit':>12}{'answer_hit':>12}")
    for mode in ("vector", "local", "hybrid"):
        recall = chain = ans = 0.0
        for item in qa:
            ev = retriever.search(item["question"], mode=mode, k=k).evidence
            docs = {e.doc_id for e in ev}
            gold = set(item["gold_docs"])
            recall += len(gold & docs) / len(gold)
            chain += gold <= docs
            ans += any(item["answer_contains"].lower() in e.text.lower() for e in ev)
        n = len(qa)
        print(f"{mode:<10}{recall / n:>12.2f}{chain / n:>12.2f}{ans / n:>12.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
