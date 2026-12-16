"""Entity and relation extraction from chunks.

LLMExtractor asks the model for typed entities and labelled relations as JSON.
HeuristicExtractor is the offline fallback: proper-noun phrases as entities and
same-sentence co-occurrence as relations. It is crude, but it makes the graph layer
testable without any model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ingest import Chunk
from .llm import ChatModel, parse_json


@dataclass(frozen=True)
class Entity:
    name: str
    type: str = "concept"
    description: str = ""


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    relation: str = "related_to"
    description: str = ""


@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


EXTRACTION_PROMPT = """You extract a knowledge graph from text.
Return JSON: {"entities": [{"name", "type", "description"}],
"relations": [{"source", "target", "relation", "description"}]}.
Rules:
- entity types: person, organization, project, product, technology, location, event, concept
- use the most complete name that appears in the text; do not invent entities
- relation is a short snake_case verb phrase (e.g. leads, supplies, depends_on, approved)
- every relation source/target must also appear in entities
- descriptions are one short sentence grounded in the text"""


class LLMExtractor:
    def __init__(self, llm: ChatModel):
        self.llm = llm

    def __call__(self, chunk: Chunk) -> Extraction:
        try:
            data = parse_json(self.llm.complete(EXTRACTION_PROMPT, chunk.text, json_mode=True))
        except (ValueError, KeyError):
            return HeuristicExtractor()(chunk)  # never lose a chunk because of one bad reply
        ents = [Entity(e["name"].strip(), e.get("type", "concept"), e.get("description", ""))
                for e in data.get("entities", []) if e.get("name", "").strip()]
        names = {e.name.casefold() for e in ents}
        rels = [Relation(r["source"].strip(), r["target"].strip(), r.get("relation", "related_to"),
                         r.get("description", ""))
                for r in data.get("relations", [])
                if r.get("source", "").casefold().strip() in names
                and r.get("target", "").casefold().strip() in names]
        return Extraction(ents, rels)


_STOP_STARTS = {
    "The", "A", "An", "This", "That", "These", "Those", "It", "Its", "In", "On", "At", "For",
    "By", "With", "From", "After", "Before", "When", "While", "If", "But", "And", "Or", "As",
    "Our", "We", "They", "He", "She", "Each", "Every", "All", "Some", "Any", "No", "To", "Of",
    "Who", "What", "Which", "Where", "Why", "How", "Is", "Are", "Was", "Were", "Do", "Does",
}
# Capitalised words, optionally joined by of/the/and/&, e.g. "Bureau of Standards", "R&D".
_PROPER = re.compile(
    r"\b([A-Z][A-Za-z0-9&\-]*(?:\s+(?:of|the|and|&|de|for)?\s*[A-Z][A-Za-z0-9&\-]*)*)"
)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


class HeuristicExtractor:
    """Offline extractor: proper-noun spans as entities, co-occurrence as relations."""

    def __init__(self, min_len: int = 3):
        self.min_len = min_len

    def _entities_in(self, sentence: str) -> list[str]:
        found = []
        for m in _PROPER.finditer(sentence):
            span = m.group(1).strip()
            words = span.split()
            while words and words[0] in _STOP_STARTS:
                words = words[1:]
            span = " ".join(words)
            if len(span) >= self.min_len and not span.isdigit() and span not in found:
                found.append(span)
        return found

    def __call__(self, chunk: Chunk) -> Extraction:
        ents: dict[str, Entity] = {}
        rels: list[Relation] = []
        for sent in _SENT.split(chunk.text):
            sent = sent.strip().lstrip("#-* ").strip()
            if len(sent.split()) < 4:  # skip headings like "Approved Suppliers."
                continue
            names = self._entities_in(sent)
            for n in names:
                ents.setdefault(n.casefold(), Entity(n, "concept", ""))
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    rels.append(Relation(a, b, "co_occurs_with", sent[:200]))
        return Extraction(list(ents.values()), rels)
