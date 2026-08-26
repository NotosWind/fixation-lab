"""Qdrant-backed fact store.

Runs in-process for tests and against a container for live recording; the code
path is identical, which is why the committed runs are reproducible.

Deduplication happens on write, by vector similarity. Near-duplicate facts are
not a storage problem — they are a fixation problem. Ten paraphrases of "the
deploy went out at 14:02" crowd the retrieved context and push the agent back
onto a topic it has already exhausted.
"""

from __future__ import annotations

from collections.abc import Iterable

from qdrant_client import QdrantClient, models

from .embeddings import Embedder
from .facts import Fact

DEDUP_THRESHOLD = 0.92


class FactStore:
    def __init__(
        self,
        embedder: Embedder,
        *,
        url: str | None = None,
        collection: str = "debrief_facts",
        dedup_threshold: float = DEDUP_THRESHOLD,
    ) -> None:
        self._embedder = embedder
        self._collection = collection
        self._dedup_threshold = dedup_threshold
        self._client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self._next_id = 0
        self.reset()

    def reset(self) -> None:
        self._client.delete_collection(self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=self._embedder.dim, distance=models.Distance.COSINE
            ),
        )
        self._next_id = 0

    def add(self, fact: Fact) -> bool:
        """Store a fact. Returns False when it duplicates something already held."""
        vector = self._embedder.embed([fact.text])[0]
        if self._duplicate_of(fact, vector):
            return False
        self._client.upsert(
            collection_name=self._collection,
            points=[
                models.PointStruct(
                    id=self._next_id, vector=vector.tolist(), payload=fact.as_payload()
                )
            ],
        )
        self._next_id += 1
        return True

    def add_all(self, facts: Iterable[Fact]) -> list[Fact]:
        return [fact for fact in facts if self.add(fact)]

    def _duplicate_of(self, fact: Fact, vector) -> bool:
        hits = self._client.query_points(
            collection_name=self._collection,
            query=vector.tolist(),
            limit=1,
            with_payload=True,
            # Same-kind only: "restarted the pod" as an action and as a ruled-out
            # hypothesis are different facts however similar the wording.
            query_filter=models.Filter(
                must=[models.FieldCondition(key="kind", match=models.MatchValue(value=fact.kind))]
            ),
        ).points
        return bool(hits) and hits[0].score >= self._dedup_threshold

    def search(self, query: str, *, limit: int = 6) -> list[Fact]:
        vector = self._embedder.embed([query])[0]
        hits = self._client.query_points(
            collection_name=self._collection,
            query=vector.tolist(),
            limit=limit,
            with_payload=True,
        ).points
        return [Fact.from_payload(hit.payload) for hit in hits]

    def all(self) -> list[Fact]:
        points, _ = self._client.scroll(
            collection_name=self._collection, limit=10_000, with_payload=True
        )
        return sorted(
            (Fact.from_payload(p.payload) for p in points), key=lambda f: (f.turn, f.kind)
        )

    def by_kind(self, kind: str) -> list[Fact]:
        return [fact for fact in self.all() if fact.kind == kind]

    def __len__(self) -> int:
        return self._client.count(collection_name=self._collection).count
