"""
Stage 2 — dense sentence embeddings (bge-small-en-v1.5 by default, IndicBERTv2 optional).

Shared by the NLP semantic classifier and the pgvector SOP retriever. If the model
cannot be loaded (offline box, no weights cached) a deterministic signed-hashing
embedder of the same dimensionality is used and tagged with a different model name,
so vectors from different embedders are never compared against each other.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Protocol

import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

EMBED_DIM = 384
HASHING_MODEL_NAME = "phasor-hashing-384"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class TextEmbedder(Protocol):
    model_name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing over word uni/bi-grams + char trigrams, L2-normalised."""

    model_name = HASHING_MODEL_NAME
    dim = EMBED_DIM

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        toks = _TOKEN_RE.findall(low)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        feats += [low[i : i + 3] for i in range(max(len(low) - 2, 0))]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        n = float(np.linalg.norm(v)) or 1.0
        return v / n

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts])


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")
        self.model_name = model_name
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim() or EMBED_DIM)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.asarray(
            self._model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


_lock = threading.Lock()
_instance: TextEmbedder | None = None


def get_embedder() -> TextEmbedder:
    """Process-wide lazy singleton; falls back to HashingEmbedder when the DL model is unavailable."""
    global _instance
    if _instance is not None:
        return _instance
    with _lock:
        if _instance is None:
            if settings.NLP_EMBED_ENABLED:
                try:
                    _instance = SentenceTransformerEmbedder(settings.NLP_EMBED_MODEL)
                    logger.info("Loaded NLP embedder %s (dim=%d)", _instance.model_name, _instance.dim)
                except Exception as exc:  # pragma: no cover - depends on local model cache / network
                    logger.warning("Embedder %s unavailable (%s); using hashing fallback", settings.NLP_EMBED_MODEL, exc)
            if _instance is None:
                _instance = HashingEmbedder()
    return _instance


def set_embedder_for_tests(embedder: TextEmbedder | None) -> None:
    global _instance
    _instance = embedder
