"""Runtime settings, read from environment variables.

Any OpenAI-compatible endpoint works (OpenAI, Azure OpenAI, Ollama, vLLM, LM Studio).
Leave LLM_BASE_URL unset to run fully offline with the heuristic extractor and the
hashing embedder: lower quality, but zero cost and no keys, which is what CI uses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_base_url: str | None
    llm_api_key: str | None
    llm_model: str
    embed_model: str
    index_dir: str

    @property
    def online(self) -> bool:
        return bool(self.llm_base_url)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_base_url=os.getenv("LLM_BASE_URL") or None,
            llm_api_key=os.getenv("LLM_API_KEY") or None,
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            embed_model=os.getenv("EMBED_MODEL", "text-embedding-3-small"),
            index_dir=os.getenv("GRAPHRAG_INDEX_DIR", ".graphrag"),
        )
