"""Build, save and load a Graph RAG index.

Indexing pipeline:
  documents -> chunks -> embeddings
            -> entity/relation extraction -> knowledge graph (with chunk provenance)
            -> communities -> community reports -> report embeddings
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .communities import CommunityReport, build_reports
from .extract import HeuristicExtractor, LLMExtractor
from .graph import KnowledgeGraph
from .ingest import Chunk, Document, chunk_document, load_corpus
from .llm import ChatModel, Embedder

INDEX_VERSION = 1


class GraphRAGIndex:
    def __init__(self, docs: list[Document], chunks: list[Chunk], chunk_vecs: np.ndarray,
                 kg: KnowledgeGraph, reports: list[CommunityReport], report_vecs: np.ndarray,
                 entity_names: list[str], entity_vecs: np.ndarray, meta: dict):
        self.docs = {d.doc_id: d for d in docs}
        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.chunk_vecs = chunk_vecs
        self.kg = kg
        self.reports = reports
        self.report_vecs = report_vecs
        self.entity_names = entity_names
        self.entity_vecs = entity_vecs
        self.meta = meta

    # ---------- build ----------
    @classmethod
    def build(cls, corpus_dir: str | Path, embedder: Embedder, llm: ChatModel | None = None,
              max_words: int = 160, overlap_words: int = 30, progress=None) -> "GraphRAGIndex":
        t0 = time.time()
        docs = load_corpus(corpus_dir)
        if not docs:
            raise ValueError(f"no .md/.txt/.rst documents found under {corpus_dir}")
        chunks = [c for d in docs for c in chunk_document(d, max_words, overlap_words)]
        chunk_vecs = embedder.embed([c.text for c in chunks])

        extractor = LLMExtractor(llm) if llm is not None else HeuristicExtractor()
        kg = KnowledgeGraph()
        for i, c in enumerate(chunks):
            kg.add_extraction(c.chunk_id, extractor(c))
            if progress:
                progress(i + 1, len(chunks))

        reports = build_reports(kg, llm)
        report_vecs = (embedder.embed([r.to_text() for r in reports]) if reports
                       else np.zeros((0, chunk_vecs.shape[1]), dtype=np.float32))
        names = kg.names()
        entity_vecs = (embedder.embed(names) if names
                       else np.zeros((0, chunk_vecs.shape[1]), dtype=np.float32))
        meta = {"version": INDEX_VERSION, "corpus": str(corpus_dir), "documents": len(docs),
                "chunks": len(chunks), "entities": kg.g.number_of_nodes(),
                "relations": kg.g.number_of_edges(), "communities": len(reports),
                "extractor": "llm" if llm is not None else "heuristic",
                "build_seconds": round(time.time() - t0, 2)}
        return cls(docs, chunks, chunk_vecs, kg, reports, report_vecs, names, entity_vecs, meta)

    # ---------- persistence ----------
    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "meta.json").write_text(json.dumps(self.meta, indent=2))
        (out / "docs.json").write_text(json.dumps([asdict(d) for d in self.docs.values()]))
        (out / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))
        (out / "graph.json").write_text(json.dumps(self.kg.to_dict()))
        (out / "reports.json").write_text(json.dumps([r.to_dict() for r in self.reports]))
        (out / "entities.json").write_text(json.dumps(self.entity_names))
        np.savez_compressed(out / "vectors.npz", chunks=self.chunk_vecs, reports=self.report_vecs,
                            entities=self.entity_vecs)
        return out

    @classmethod
    def load(cls, index_dir: str | Path) -> "GraphRAGIndex":
        d = Path(index_dir)
        if not (d / "meta.json").exists():
            raise FileNotFoundError(f"no index at {d}; run `graphrag index <folder>` first")
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("version") != INDEX_VERSION:
            raise ValueError(f"index version {meta.get('version')} != {INDEX_VERSION}; rebuild it")
        vecs = np.load(d / "vectors.npz")
        return cls(
            docs=[Document(**x) for x in json.loads((d / "docs.json").read_text())],
            chunks=[Chunk(**x) for x in json.loads((d / "chunks.json").read_text())],
            chunk_vecs=vecs["chunks"],
            kg=KnowledgeGraph.from_dict(json.loads((d / "graph.json").read_text())),
            reports=[CommunityReport(**x) for x in json.loads((d / "reports.json").read_text())],
            report_vecs=vecs["reports"],
            entity_names=json.loads((d / "entities.json").read_text()),
            entity_vecs=vecs["entities"],
            meta=meta,
        )
