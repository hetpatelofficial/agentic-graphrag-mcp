"""LLM and embedding backends.

Two families, same interface:
- OpenAI-compatible HTTP (works with OpenAI, Ollama, vLLM, LM Studio, Azure-compatible gateways)
- Offline: a deterministic hashing embedder and no chat model, so the whole pipeline
  runs in CI and on a laptop with no keys.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Protocol

import numpy as np

from .config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


class ChatModel(Protocol):
    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str: ...


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class HashingEmbedder:
    """Feature-hashed bag of unigrams + bigrams. Deterministic, dependency-free, offline.

    Not semantic like a neural embedder, but good enough to exercise the whole system and
    to compare retrieval strategies fairly against each other.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = _TOKEN.findall(text.lower())
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                sign = 1.0 if (h >> 63) & 1 else -1.0
                out[i, h % self.dim] += sign
        return _normalize(out)


class OpenAICompatible:
    """Minimal client for /chat/completions and /embeddings. No SDK dependency."""

    def __init__(self, settings: Settings, timeout: float = 60.0):
        import httpx  # imported lazily so the offline path has no network dependency

        if not settings.llm_base_url:
            raise ValueError("LLM_BASE_URL is not set")
        headers = {"Content-Type": "application/json"}
        if settings.llm_api_key:
            headers["Authorization"] = f"Bearer {settings.llm_api_key}"
        self._http = httpx.Client(base_url=settings.llm_base_url.rstrip("/"), headers=headers,
                                  timeout=timeout)
        self.model = settings.llm_model
        self.embed_model = settings.embed_model
        self.dim = 0  # set on first embedding call

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        body: dict = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = self._http.post("/chat/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        for start in range(0, len(texts), 64):
            r = self._http.post("/embeddings",
                                json={"model": self.embed_model, "input": texts[start:start + 64]})
            r.raise_for_status()
            vecs.extend(d["embedding"] for d in r.json()["data"])
        m = _normalize(np.asarray(vecs, dtype=np.float32))
        self.dim = m.shape[1]
        return m


def parse_json(text: str) -> dict:
    """Parse a JSON object from a model reply, tolerating ```json fences and leading prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


def build_backends(settings: Settings) -> tuple[ChatModel | None, Embedder]:
    """Return (chat model or None, embedder) for the current settings."""
    if settings.online:
        client = OpenAICompatible(settings)
        return client, client
    return None, HashingEmbedder()
