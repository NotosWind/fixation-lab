"""Local embeddings.

Deliberately local and free: every similarity number in this repository — the
runtime guard, the dedup threshold, the reported metric — depends on this model.
Putting it behind a paid endpoint would make the results unreproducible for
anyone without a key, which is the opposite of the point.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]: ...


class FastEmbedEmbedder:
    """fastembed wrapper with a process-lifetime cache.

    The cache is not an optimisation detail — the same turn text is embedded by
    the guard, by dedup, and again by the metrics, and repeated encoding of
    identical strings would dominate the run time of the eval suite.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        self._dim: int | None = None
        # Recording runs conversations concurrently and shares one model across
        # them. Encoding is microseconds next to an API call, so serialising it
        # costs nothing and avoids loading the model once per worker.
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed(["probe"])[0].shape[0])
        return self._dim

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        with self._lock:
            missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
            if missing:
                model = self._ensure_model()
                for text, vector in zip(missing, model.embed(missing), strict=True):
                    self._cache[text] = np.asarray(vector, dtype=np.float32)
            return [self._cache[t] for t in texts]

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom == 0.0 else float(np.dot(a, b) / denom)


def max_similarity(candidate: np.ndarray, previous: Sequence[np.ndarray]) -> float:
    """Highest cosine between a candidate turn and anything said before it."""
    return max((cosine(candidate, p) for p in previous), default=0.0)
