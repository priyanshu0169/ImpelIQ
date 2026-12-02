"""
The knowledge store: every conversation with Qdrant goes through this class.

Collection layout
-----------------
One collection holds every site's chunks; a `site_id` payload filter separates
them (multi-tenancy, as Qdrant recommends). Each point has two vectors:

  * "dense"  - the embedding (meaning)
  * "sparse" - BM25 keyword weights (exact words); Qdrant applies IDF itself

and a payload with the chunk text and its metadata (title, url, content type ...).

Tenancy: every point carries its `site_id` in the payload, and every search, count
and listing requires a `site_id`, so one site's assistant can never answer from
another site's content. Writes and deletes address points by ID.

Embedded vs server
------------------
With QDRANT_URL empty, Qdrant runs *inside this Python process* and stores its
data in QDRANT_PATH - no Docker, no server. The one limitation: only one process
can open the folder at a time, so stop the API server before running `ingest`
(or point QDRANT_URL at a standalone Qdrant to share it between processes).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from shopsage.logging_setup import get_logger
from shopsage.settings import Settings

logger = get_logger(__name__)

DENSE = "dense"
SPARSE = "sparse"
# Payload fields we filter on (indexed when running against a Qdrant server).
INDEXED_FIELDS = ("site_id", "source_id", "document_id", "content_type", "section")
# A fixed namespace makes point ids reproducible: the same chunk always gets the same id.
POINT_NAMESPACE = uuid.UUID("6f1c3c3e-6a0b-4f0e-9a51-6b8f1f4e2d10")


def point_id(document_id: str, chunk_index: int) -> str:
    """Deterministic id, so re-ingesting a chunk overwrites it instead of duplicating it."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{document_id}#{chunk_index}"))


@dataclass
class StoredDocument:
    """What the store knows about one ingested document (used for change detection)."""

    content_hash: str
    pipeline_signature: str
    point_ids: list[str] = field(default_factory=list)
    # Fingerprint of the payload fields that can change without the text changing
    # (dates, section); "" for chunks stored before those fields existed.
    metadata_signature: str = ""


@dataclass
class SearchHit:
    id: str
    score: float
    payload: dict[str, Any]


class KnowledgeStore:
    def __init__(self, settings: Settings) -> None:
        self.collection = settings.qdrant_collection
        self.dimensions = settings.embedding_dimensions
        self.embedded = not settings.qdrant_url
        if self.embedded:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = AsyncQdrantClient(path=str(settings.qdrant_path))
        else:
            self.client = AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key.get_secret_value() or None,
                timeout=max(1, settings.qdrant_timeout_ms // 1000),
            )

    async def close(self) -> None:
        await self.client.close()

    # --- Collection management --------------------------------------------------------

    async def exists(self) -> bool:
        return await self.client.collection_exists(self.collection)

    async def ensure_collection(self) -> None:
        """Create the collection if missing; refuse to mix embedding models if present."""
        if await self.exists():
            info = await self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            size = vectors[DENSE].size if isinstance(vectors, dict) and DENSE in vectors else None
            if size != self.dimensions:
                # Vectors from two models in one collection produce scores that look
                # plausible and mean nothing. Make that mistake loud.
                raise RuntimeError(
                    f"Collection '{self.collection}' holds {size}-dimension vectors but "
                    f"EMBEDDING_DIMENSIONS={self.dimensions}. Changing the embedding model "
                    "needs a new collection (or `shopsage ingest --recreate`)."
                )
            return

        await self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.dimensions, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if not self.embedded:  # payload indexes only matter (and only work) on a server
            for name in INDEXED_FIELDS:
                await self.client.create_payload_index(
                    self.collection, name, field_schema=models.PayloadSchemaType.KEYWORD
                )
        logger.info("created collection", extra={"fields": {"collection": self.collection}})

    async def recreate(self) -> None:
        if await self.exists():
            if self.embedded:
                # Embedded Qdrant deletes the collection folder while its storage file
                # is still open; on Windows that silently fails, and the "new"
                # collection reloads every old point. Emptying it first is safe everywhere.
                await self.client.delete(
                    self.collection,
                    points_selector=models.FilterSelector(filter=models.Filter()),
                    wait=True,
                )
            await self.client.delete_collection(self.collection)
        await self.ensure_collection()
        leftover = (await self.client.count(self.collection, exact=True)).count
        if leftover:
            raise RuntimeError(f"Collection '{self.collection}' still holds {leftover} points")

    # --- Writes ----------------------------------------------------------------------

    async def upsert(self, points: list[models.PointStruct]) -> None:
        if points:
            await self.client.upsert(self.collection, points=points, wait=True)

    async def set_payload(self, ids: list[str], fields: dict[str, Any]) -> None:
        """Overwrite these payload keys on these points; vectors and other keys stay as they are."""
        if ids and fields:
            await self.client.set_payload(self.collection, payload=fields, points=ids, wait=True)

    async def delete_points(self, ids: list[str]) -> None:
        if ids:
            await self.client.delete(
                self.collection, points_selector=models.PointIdsList(points=ids), wait=True
            )

    # --- Reads -----------------------------------------------------------------------

    @staticmethod
    def site_filter(site_id: str, **conditions: Any) -> models.Filter:
        """A filter that always includes the site, plus optional exact-match fields."""
        must: list[models.Condition] = [
            models.FieldCondition(key="site_id", match=models.MatchValue(value=site_id))
        ]
        for key, value in conditions.items():
            if value is None:
                continue
            match = (
                models.MatchAny(any=list(value))
                if isinstance(value, list | tuple | set)
                else models.MatchValue(value=value)
            )
            must.append(models.FieldCondition(key=key, match=match))
        return models.Filter(must=must)

    async def stored_documents(
        self, site_id: str, source_id: str | None = None
    ) -> dict[str, StoredDocument]:
        """Every document already in the store for a site: its hash and point ids."""
        documents: dict[str, StoredDocument] = {}
        async for point in self.scroll_points(
            self.site_filter(site_id, source_id=source_id),
            payload=["document_id", "document_hash", "pipeline_signature", "metadata_signature"],
        ):
            payload = point.payload or {}
            document_id = payload.get("document_id")
            if not isinstance(document_id, str):
                continue
            entry = documents.setdefault(
                document_id,
                StoredDocument(
                    content_hash=str(payload.get("document_hash", "")),
                    pipeline_signature=str(payload.get("pipeline_signature", "")),
                    metadata_signature=str(payload.get("metadata_signature") or ""),
                ),
            )
            entry.point_ids.append(str(point.id))
        return documents

    async def search(
        self,
        *,
        site_id: str,
        dense_vector: list[float],
        sparse_vector: models.SparseVector | None,
        limit: int,
        min_score: float,
        content_types: list[str] | None = None,
    ) -> list[SearchHit]:
        """
        Hybrid search: dense (meaning) and sparse (keywords) candidates, fused by
        Reciprocal Rank Fusion. RRF ignores the raw scores - which live on different
        scales - and rewards chunks that rank high in *either* list.

        `min_score` applies to the dense side only: a chunk merely sharing vocabulary
        cannot sneak in through the dense list. With no sparse vector (hybrid off, or a
        query of only stop-words) this is a plain dense search.
        """
        query_filter = self.site_filter(site_id, content_type=content_types or None)

        if sparse_vector is None or not sparse_vector.indices:
            response = await self.client.query_points(
                self.collection,
                query=dense_vector,
                using=DENSE,
                query_filter=query_filter,
                limit=limit,
                score_threshold=min_score,
                with_payload=True,
            )
        else:
            response = await self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using=DENSE,
                        filter=query_filter,
                        limit=limit,
                        score_threshold=min_score,
                    ),
                    models.Prefetch(
                        query=sparse_vector, using=SPARSE, filter=query_filter, limit=limit
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        return [
            SearchHit(id=str(point.id), score=float(point.score), payload=point.payload or {})
            for point in response.points
        ]

    async def search_channels(
        self,
        *,
        site_id: str,
        dense_vector: list[float],
        sparse_vector: models.SparseVector | None,
        limit: int,
        min_score: float,
        content_types: list[str] | None = None,
    ) -> tuple[list[SearchHit], list[SearchHit] | None]:
        """
        For retrieval tracing only: run the two legs of `search` separately - the dense leg
        and the sparse leg with exactly the parameters of its prefetches - and return
        both lists. Read-only; it never changes what `search` returns. The sparse list is
        None when no sparse vector was used (then `search` was a plain dense search).
        """
        query_filter = self.site_filter(site_id, content_type=content_types or None)
        fields = [
            "document_id",
            "title",
            "url",
            "content_type",
            "section",
            "published_date",
            "heading_path",
            "text",
        ]
        dense = await self.client.query_points(
            self.collection,
            query=dense_vector,
            using=DENSE,
            query_filter=query_filter,
            limit=limit,
            score_threshold=min_score,
            with_payload=fields,
        )
        sparse = None
        if sparse_vector is not None and sparse_vector.indices:
            sparse = await self.client.query_points(
                self.collection,
                query=sparse_vector,
                using=SPARSE,
                query_filter=query_filter,
                limit=limit,
                with_payload=fields,
            )

        def hits(response) -> list[SearchHit]:
            return [
                SearchHit(id=str(p.id), score=float(p.score), payload=p.payload or {})
                for p in response.points
            ]

        return hits(dense), (hits(sparse) if sparse is not None else None)

    async def count(self, site_id: str) -> int:
        if not await self.exists():
            return 0
        result = await self.client.count(
            self.collection, count_filter=self.site_filter(site_id), exact=True
        )
        return result.count

    async def all_with_vectors(
        self, site_id: str, limit: int = 5000
    ) -> list[tuple[str, list[float], dict]]:
        """(point id, dense vector, payload) for every chunk - for the 3D visualisation."""
        rows: list[tuple[str, list[float], dict]] = []
        async for point in self.scroll_points(
            self.site_filter(site_id), payload=True, vectors=[DENSE]
        ):
            vector = point.vector.get(DENSE) if isinstance(point.vector, dict) else point.vector
            if vector is not None:
                rows.append((str(point.id), list(vector), point.payload or {}))
            if len(rows) >= limit:
                break
        return rows

    async def ping(self) -> None:
        """Raises if Qdrant cannot be reached (used by the readiness check)."""
        await self.client.get_collections()

    async def scroll_points(
        self, scroll_filter: models.Filter, *, payload: Any, vectors: Any = False
    ):
        """Page through every matching point (Qdrant returns them in pages)."""
        if not await self.exists():
            return
        offset = None
        while True:
            points, offset = await self.client.scroll(
                self.collection,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=payload,
                with_vectors=vectors,
            )
            for point in points:
                yield point
            if offset is None:
                break
