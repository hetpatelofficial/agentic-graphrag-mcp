from pathlib import Path

import pytest

from graphrag_agent.index import GraphRAGIndex
from graphrag_agent.llm import HashingEmbedder

CORPUS = Path(__file__).resolve().parents[1] / "examples" / "northwind"


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="session")
def index(embedder):
    return GraphRAGIndex.build(CORPUS, embedder, llm=None)
