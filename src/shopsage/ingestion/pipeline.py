"""
The ingestion pipeline: fill the knowledge base.

    crawl ──► skip if unchanged ──► chunk (+ LLM enrichment) ──► embed ──► store ──► prune
      └──► snapshot on disk (see snapshots.py)

It is a batch job, run from the command line, never during a customer's request:

    shopsage ingest   crawl the website, save a snapshot, and index it - in one pass
    shopsage crawl    crawl and save a snapshot only (no LLM, no Qdrant)
    shopsage index    index a saved snapshot (no crawling)

All three run the same code: a "content source" is anything with an `id`, an async
`fetch()` that yields Documents and a `stats()` with a `failed` count - a live
crawler, a crawler being recorded into a snapshot, or a snapshot being replayed.

Idempotent
    Every stored chunk remembers its document's content hash and a "pipeline
    signature" (chunking settings + models). A document whose hash and signature
    are unchanged is skipped entirely - no LLM call, no embedding call. Re-running
    an unchanged site costs a crawl and nothing else.

Metadata refresh
    Dates and the content section live in the payload but not in the content hash. When
    only they changed (a snapshot that now carries dates, a section added to the site
    profile), the stored chunks get the new values in place - again no LLM call and
    no embedding call, and the chunks themselves stay byte-for-byte the same.

Safe deletion ("pruning")
    A page removed from the website must not keep answering questions forever. But a
    crawl that failed halfway must not be mistaken for "the site shrank" and wipe 90%
    of the knowledge base. So pruning only happens when the crawl had zero failures
    and saw at least half of what is currently stored.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from qdrant_client import models

from shopsage.documents import Document
from shopsage.ingestion.chunking import Chunk, heading_trail
from shopsage.ingestion.llm_chunking import make_chunks
from shopsage.ingestion.snapshots import SnapshotWriter
from shopsage.ingestion.sparse import Bm25Encoder
from shopsage.llm import embeddings
from shopsage.logging_setup import get_logger
from shopsage.scraper import SourceStats, build_crawlers
from shopsage.settings import Settings
from shopsage.site_profile import SiteProfile
from shopsage.vector_store import KnowledgeStore, StoredDocument, point_id

logger = get_logger(__name__)

MINIMUM_PRUNE_COVERAGE = 0.5


class ContentSource(Protocol):
    """What the pipeline needs from a source of documents."""

    id: str

    def fetch(self) -> AsyncIterator[Document]: ...

    def stats(self) -> SourceStats: ...


@dataclass
class SourceReport:
    source_id: str
    documents_seen: int = 0
    documents_processed: int = 0
    documents_unchanged: int = 0
    documents_metadata_updated: int = 0  # unchanged text, refreshed dates/section
    chunks_written: int = 0
    chunks_deleted: int = 0
    failures: int = 0
    pruned_documents: int = 0
    prune_skipped_reason: str = ""


@dataclass
class IngestionReport:
    sources: list[SourceReport] = field(default_factory=list)
    duration_seconds: float = 0.0
    snapshot: str = ""  # the snapshot written (ingest) or read (index), if any

    def as_dict(self) -> dict:
        return asdict(self)


def pipeline_signature(profile: SiteProfile, settings: Settings) -> str:
    """
    A fingerprint of everything that changes what a chunk looks like.

    If any of these change (chunk size, strategy, embedding model ...), every
    document must be re-processed even though its content did not change.
    """
    relevant = {
        "ingestion": profile.ingestion.model_dump(exclude={"enrichment_concurrency"}),
        "embedding_model": settings.embedding_model,
        "utility_model": settings.utility_model
        if profile.ingestion.chunking_strategy != "structure"
        else "",
        "version": 1,  # bump when the code changes how chunks are built
    }
    digest = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()
    return digest[:16]


def metadata_payload(document: Document, profile: SiteProfile) -> dict:
    """
    The payload fields every chunk of a document carries for date-aware retrieval.

    Every key is always present (None when unknown), so refreshing them in place also
    clears a date the site no longer declares. `metadata_signature` fingerprints them.
    """
    section = profile.content.section_for(document.url)
    metadata = document.metadata
    fields = {
        "section": section.id if section else None,
        "published_date": metadata.get("published_date"),
        "published_at": metadata.get("published_at"),
        "published_date_source": metadata.get("published_date_source"),
        # A snapshot taken before dates were extracted says so, rather than "missing".
        "published_date_status": metadata.get("published_date_status", "not_extracted"),
        "event_start_date": metadata.get("event_start_date"),
        "webinar_session_date": metadata.get("webinar_session_date"),
    }
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    return {**fields, "metadata_signature": digest[:16]}


class IngestionPipeline:
    def __init__(self, profile: SiteProfile, settings: Settings, store: KnowledgeStore) -> None:
        self.profile = profile
        self.settings = settings
        self.store = store
        self.sparse = Bm25Encoder()
        self.signature = pipeline_signature(profile, settings)
        # Limits how many documents are being chunked/enriched/embedded at once.
        self._slots = asyncio.Semaphore(profile.ingestion.enrichment_concurrency)

    async def run(
        self,
        *,
        source_id: str | None = None,
        force: bool = False,
        prune: bool = True,
        recreate: bool = False,
        sources: list[ContentSource] | None = None,
        snapshot: SnapshotWriter | None = None,
    ) -> IngestionReport:
        """
        `sources`  - index these instead of crawling (e.g. `Snapshot.sources()`).
        `snapshot` - also record every crawled document into this snapshot.
        """
        started = time.perf_counter()
        if sources is None:
            sources = build_crawlers(self.profile, source_id)
        if snapshot is not None:
            sources = [snapshot.record(source) for source in sources]

        report = IngestionReport()
        try:
            if recreate:
                await self.store.recreate()
            else:
                await self.store.ensure_collection()
            for source in sources:
                report.sources.append(await self._ingest_source(source, force=force, prune=prune))
        except BaseException:
            if snapshot is not None:
                snapshot.abandon()  # a crawl that crashed is not a snapshot
            raise
        if snapshot is not None:
            report.snapshot = snapshot.finish().id
        report.duration_seconds = round(time.perf_counter() - started, 1)
        logger.info("ingestion finished", extra={"fields": {"duration_s": report.duration_seconds}})
        return report

    # --- One source ------------------------------------------------------------------

    async def _ingest_source(
        self, crawler: ContentSource, *, force: bool, prune: bool
    ) -> SourceReport:
        site_id = self.profile.identity.site_id
        report = SourceReport(source_id=crawler.id)
        stored = await self.store.stored_documents(site_id, crawler.id)
        seen: set[str] = set()
        pending: set[asyncio.Task] = set()

        logger.info(
            "source started",
            extra={"fields": {"source": crawler.id, "stored_documents": len(stored)}},
        )

        async for document in crawler.fetch():
            seen.add(document.id)
            report.documents_seen += 1
            previous = stored.get(document.id)
            if not force and self._unchanged(document, previous):
                report.documents_unchanged += 1
                await self._refresh_if_needed(document, previous, report)
                continue

            # Process documents concurrently while the crawl continues, but never let
            # more than a handful pile up in memory.
            pending.add(asyncio.create_task(self._process(document, previous, report)))
            if len(pending) >= self.profile.ingestion.enrichment_concurrency * 2:
                _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)

            if report.documents_seen % 25 == 0:
                logger.info(
                    "progress",
                    extra={
                        "fields": {
                            "seen": report.documents_seen,
                            "processed": report.documents_processed,
                            "unchanged": report.documents_unchanged,
                        }
                    },
                )

        if pending:
            await asyncio.gather(*pending)

        report.failures += crawler.stats().failed
        if prune:
            await self._prune(stored, seen, report)
        else:
            report.prune_skipped_reason = "disabled"

        logger.info("source finished", extra={"fields": asdict(report)})
        return report

    def _unchanged(self, document: Document, previous: StoredDocument | None) -> bool:
        return (
            previous is not None
            and previous.content_hash == document.content_hash
            and previous.pipeline_signature == self.signature
        )

    async def _refresh_if_needed(
        self, document: Document, previous: StoredDocument, report: SourceReport
    ) -> None:
        try:
            if await self.refresh_metadata(document, previous):
                report.documents_metadata_updated += 1
        except Exception:  # noqa: BLE001 - one bad page must not stop the run
            report.failures += 1
            logger.exception("metadata refresh failed", extra={"fields": {"url": document.url}})

    async def refresh_metadata(self, document: Document, previous: StoredDocument) -> bool:
        """Write the document's date/section payload onto its stored chunks if it changed."""
        fields = metadata_payload(document, self.profile)
        if fields["metadata_signature"] == previous.metadata_signature:
            return False
        await self.store.set_payload(previous.point_ids, fields)
        return True

    # --- One document ------------------------------------------------------------------

    async def _process(
        self, document: Document, previous: StoredDocument | None, report: SourceReport
    ) -> None:
        async with self._slots:
            try:
                chunks = await make_chunks(document, self.profile)
                points = await self._to_points(document, chunks)
                await self.store.upsert(points)

                # Chunks that existed before but no longer do (the page got shorter).
                new_ids = {str(point.id) for point in points}
                orphans = [
                    pid for pid in (previous.point_ids if previous else []) if pid not in new_ids
                ]
                await self.store.delete_points(orphans)

                report.documents_processed += 1
                report.chunks_written += len(points)
                report.chunks_deleted += len(orphans)
                logger.debug(
                    "document ingested",
                    extra={
                        "fields": {
                            "url": document.url,
                            "chunks": len(points),
                            "deleted": len(orphans),
                        }
                    },
                )
            except Exception:  # noqa: BLE001 - one bad page must not stop the run
                report.failures += 1
                logger.exception(
                    "document failed", extra={"fields": {"url": document.url or document.reference}}
                )

    async def _to_points(self, document: Document, chunks: list[Chunk]) -> list[models.PointStruct]:
        texts = [chunk.embedding_text(document) for chunk in chunks]
        dense_vectors = await embeddings().aembed_documents(texts)
        for vector in dense_vectors:
            if len(vector) != self.settings.embedding_dimensions:
                raise RuntimeError(
                    f"Embedding model returned {len(vector)} dimensions; "
                    f"EMBEDDING_DIMENSIONS is {self.settings.embedding_dimensions}"
                )

        ingested_at = datetime.now(UTC).isoformat()
        dates = metadata_payload(document, self.profile)
        points = []
        for chunk, text, dense in zip(chunks, texts, dense_vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=point_id(document.id, chunk.index),
                    vector={"dense": dense, "sparse": self.sparse.encode_document(text)},
                    payload={
                        # Identity and tenancy
                        "site_id": document.site_id,
                        "source_id": document.source_id,
                        "document_id": document.id,
                        "chunk_index": chunk.index,
                        # What retrieval and citations need
                        "content_type": document.content_type,
                        "title": document.title,
                        "url": document.url,
                        "heading_path": heading_trail("", chunk.heading_path),
                        "headline": chunk.headline,
                        "summary": chunk.summary,
                        "text": chunk.body,
                        # Date-aware retrieval: section, dates (+ metadata_signature)
                        **dates,
                        # Change detection
                        "document_hash": document.content_hash,
                        "pipeline_signature": self.signature,
                        "ingested_at": ingested_at,
                    },
                )
            )
        return points

    # --- Pruning --------------------------------------------------------------------------

    async def _prune(
        self, stored: dict[str, StoredDocument], seen: set[str], report: SourceReport
    ) -> None:
        if report.failures > 0:
            report.prune_skipped_reason = (
                "the run had failures; an unseen page may just be unreachable"
            )
        elif stored and len(seen & stored.keys()) / len(stored) < MINIMUM_PRUNE_COVERAGE:
            report.prune_skipped_reason = (
                "the crawl covered too little of what is stored to be trusted"
            )
        if report.prune_skipped_reason:
            logger.warning(
                "skipping prune", extra={"fields": {"reason": report.prune_skipped_reason}}
            )
            return

        removed = [doc_id for doc_id in stored if doc_id not in seen]
        ids = [pid for doc_id in removed for pid in stored[doc_id].point_ids]
        await self.store.delete_points(ids)
        report.pruned_documents = len(removed)
        report.chunks_deleted += len(ids)
        if removed:
            logger.info(
                "pruned removed documents",
                extra={"fields": {"documents": len(removed), "chunks": len(ids)}},
            )
