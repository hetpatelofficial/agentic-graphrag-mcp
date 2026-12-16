"""Agentic Graph RAG with an MCP server."""

from .index import GraphRAGIndex
from .retrieve import Evidence, Retriever

__all__ = ["GraphRAGIndex", "Retriever", "Evidence"]
__version__ = "0.1.0"
