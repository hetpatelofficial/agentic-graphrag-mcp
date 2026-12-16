from graphrag_agent.ingest import Document, chunk_document, load_corpus

from .conftest import CORPUS


def test_load_corpus_reads_markdown_with_titles():
    docs = load_corpus(CORPUS)
    ids = {d.doc_id for d in docs}
    assert "project-kestrel" in ids and "suppliers" in ids
    kestrel = next(d for d in docs if d.doc_id == "project-kestrel")
    assert kestrel.title == "Project Kestrel"


def test_chunking_respects_size_and_overlaps():
    words = [f"w{i}" for i in range(500)]
    doc = Document("d", "d.md", "d", " ".join(words))
    chunks = chunk_document(doc, max_words=100, overlap_words=20)
    assert all(len(c.text.split()) <= 100 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]  # overlap carried over
    assert [c.chunk_id for c in chunks][:2] == ["d#0", "d#1"]


def test_short_paragraphs_are_packed_together():
    doc = Document("d", "d.md", "d", "one two\n\nthree four\n\nfive six")
    chunks = chunk_document(doc, max_words=50)
    assert len(chunks) == 1
    assert chunks[0].text == "one two three four five six"
