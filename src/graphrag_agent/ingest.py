"""Load a folder of text/markdown documents and split it into overlapping chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt", ".rst"}


@dataclass(frozen=True)
class Document:
    doc_id: str
    path: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int


def load_corpus(root: str | Path) -> list[Document]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    paths = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED and p.is_file()
    )
    docs = []
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        rel = p.relative_to(root) if root.is_dir() else Path(p.name)
        doc_id = rel.with_suffix("").as_posix()
        title_match = re.search(r"^#\s+(.+)$", text, re.M)
        title = title_match.group(1).strip() if title_match else rel.stem.replace("-", " ")
        docs.append(Document(doc_id=doc_id, path=str(p), title=title, text=text))
    return docs


def _paragraphs(text: str) -> list[str]:
    """Split on blank lines; turn markdown headings into standalone sentences.

    "# Incident Log" becomes "Incident Log." so a heading never fuses with the first
    sentence below it (which would create junk entities like "Incident Log INC-42").
    """
    text = re.sub(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$", lambda m: m.group(1).rstrip(".:") + ".\n",
                  text, flags=re.M)
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def chunk_document(doc: Document, max_words: int = 160, overlap_words: int = 30) -> list[Chunk]:
    """Greedy paragraph packing with a word-level overlap between consecutive chunks.

    Paragraph boundaries are kept where possible because they carry meaning; very long
    paragraphs are split on words. Overlap keeps facts that straddle a boundary retrievable.
    """
    words_per_para = [p.split() for p in _paragraphs(doc.text)]
    chunks: list[list[str]] = []
    current: list[str] = []
    for words in words_per_para:
        while len(words) > max_words:  # oversized paragraph
            if current:
                chunks.append(current)
                current = []
            chunks.append(words[:max_words])
            words = words[max_words - overlap_words:]
        if len(current) + len(words) > max_words and current:
            chunks.append(current)
            current = current[-overlap_words:] if overlap_words else []
        current = current + words
    if current:
        chunks.append(current)
    return [Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, text=" ".join(ws), position=i)
            for i, ws in enumerate(chunks)]
