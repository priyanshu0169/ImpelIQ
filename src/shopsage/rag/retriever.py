"""
The advanced retrieval pipeline: question in, the best few chunks out.

    question + history
        │
        ├─ 1. plan ............ rewrite + multi-query + content-type hints   (query_planner.py)
        ├─ 2. embed ........... all queries in one embedding call
        ├─ 3. hybrid search ... dense + BM25 per query (+ filtered by type)  (vector_store.py)
        ├─ 4. fuse ............ Reciprocal Rank Fusion across all searches
        ├─ 5. rerank .......... LLM scores 0-10; drop below the floor        (reranker.py)
        ├─ 6. diversify ....... max chunks per page, no duplicates           (context.py)
        └─ 7. compress ........ optional: keep only relevant sentences       (compressor.py)

Only for questions that explicitly ask for the newest or upcoming items ("latest case
studies", "upcoming events"), recency.py adds the newest dated documents before step 5
and orders relevant dated chunks by date after it. Other questions skip it entirely.

Every step can be switched off in the site profile's `retrieval` section, and the
evaluation dashboard can override them per run - so the value of each technique is
something you measure, not something you assume.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document as LangChainDocument
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from shopsage.ingestion.sparse import Bm25Encoder
from shopsage.llm import embeddings
from shopsage.logging_setup import get_logger
from shopsage.rag.compressor import compress
from shopsage.rag.context import RECENCY_EXCERPT_CHARACTERS, diversify, shorten
from shopsage.rag.models import RetrievedChunk
from shopsage.rag.offerings import (
    OfferingContext,
    defining_excerpt,
    detect_offerings,
    site_host,
    with_defining_excerpts,
    with_offering_mentions,
)
from shopsage.rag.query_planner import QueryPlan, plan_queries
from shopsage.rag.recency import (
    RECENCY_QUERY,
    RecencyContext,
    dated_candidates,
    detect_recency,
    order_by_date,
    today_in,
    with_substance,
)
from shopsage.rag.reranker import rerank
from shopsage.rag.trace import RetrievalTrace
from shopsage.site_profile import Offering, Retrieval, SiteProfile
from shopsage.vector_store import KnowledgeStore

logger = get_logger(__name__)

# The standard RRF constant: dampens the advantage of rank 1 over rank 2.
RRF_K = 60


@dataclass
class RetrievalResult:
    question: str
    plan: QueryPlan
    candidates: list[RetrievedChunk] = field(default_factory=list)  # fused, before reranking
    chunks: list[RetrievedChunk] = field(default_factory=list)  # final, best first
    timings_ms: dict[str, int] = field(default_factory=dict)
    recency: RecencyContext | None = None  # set only for "latest"/"upcoming" questions
    offerings: OfferingContext | None = None  # set only for questions about offerings

    @property
    def grounded(self) -> bool:
        return bool(self.chunks)


class AdvancedRetriever:
    def __init__(
        self,
        store: KnowledgeStore,
        profile: SiteProfile,
        today: Callable[[], date] | None = None,
    ) -> None:
        self.store = store
        self.profile = profile
        self.sparse = Bm25Encoder()
        # What "upcoming" is measured against; replaceable so tests can fix the date.
        self.today = today or (lambda: today_in(profile.localization.timezone))
        # Offering id -> its defining excerpt (None when the quotation is not stored).
        self._defining: dict[str, RetrievedChunk | None] = {}

    async def retrieve(
        self,
        question: str,
        history: list[dict] | None = None,
        settings: Retrieval | None = None,
        trace: RetrievalTrace | None = None,
    ) -> RetrievalResult:
        """
        Run the whole pipeline. `settings` overrides the profile (used by evaluation).
        `trace`, when given, records each stage (see trace.py); it never changes the result.
        """
        settings = settings or self.profile.retrieval
        timings: dict[str, int] = {}
        clock = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            timings[name] = round((now - clock) * 1000)
            clock = now

        if trace is not None:
            trace.record_settings(settings)

        # 1. Plan the searches.
        plan = await plan_queries(question, history or [], self.profile, settings, trace=trace)
        lap("plan")
        if trace is not None:
            trace.record_plan(question, plan)

        # 2-4. Search with every query (and every content-type hint), then fuse.
        candidates = await self._search_all(plan, settings, trace)
        lap("search")
        if trace is not None:
            trace.record_fusion(candidates)
        result = RetrievalResult(
            question=question, plan=plan, candidates=candidates, timings_ms=timings
        )

        # Recency questions only: the newest dated items of the sections asked about.
        # Added only when the reranker can vouch for their relevance.
        dated: list[RetrievedChunk] = []
        intent = (
            detect_recency(f"{question}\n{plan.standalone_question}", self.profile.content.sections)
            if settings.recency
            else None
        )
        if intent is not None:
            today = self.today()
            found, coverage = await dated_candidates(
                self.store,
                self.profile.identity.site_id,
                intent,
                today,
                settings.recency_candidates,
            )
            # An index without section/date payload (built before dates existed and not
            # re-indexed since) has nothing to order by: retrieve as for any question.
            if any(item.total for item in coverage):
                result.recency = RecencyContext(intent=intent, today=today, coverage=coverage)
                dated = found if settings.reranking else []
            lap("recency")
            if trace is not None:
                trace.recency = {
                    "mode": intent.mode,
                    "sections": [section.id for section in intent.sections],
                    "active": result.recency is not None,
                    "dated_candidates": [chunk.id for chunk in dated],
                }
                for chunk in dated:
                    trace.note(chunk)
        # Questions about the company's products and platforms (see offerings.py).
        result.offerings = detect_offerings(
            f"{question}\n{plan.standalone_question}",
            self.profile.content.offerings,
            site_host(self.profile),
        )
        if trace is not None and result.offerings is not None:
            trace.offerings = {
                "named": [item.name for item in result.offerings.named],
                "listing": result.offerings.listing,
            }
        if not candidates and not dated:
            if trace is not None:
                trace.record_final([], timings)
            return result

        # 5. Rerank: re-order by real relevance, and drop what is plainly irrelevant.
        chunks = candidates[: settings.rerank_candidates]
        known = {chunk.id for chunk in chunks}
        chunks += [chunk for chunk in dated if chunk.id not in known]
        if trace is not None:
            trace.record_rerank_input(
                chunks, candidates[settings.rerank_candidates :], settings.rerank_candidates
            )
        scored: dict[str, RetrievedChunk] = {}
        if settings.reranking:
            chunks = await rerank(
                plan.standalone_question, chunks, result.recency, self.profile.content.sections
            )
            scored = {chunk.id: chunk for chunk in chunks}
            reranked = chunks
            if any(chunk.rerank_score is not None for chunk in chunks):
                chunks = [c for c in chunks if (c.rerank_score or 0) >= settings.min_rerank_score]
                if trace is not None:
                    trace.record_rerank("scored", reranked, chunks, floor=settings.min_rerank_score)
            else:
                # Reranking failed: date-scan candidates were never judged relevant.
                chunks = [c for c in chunks if c.matched_queries != [RECENCY_QUERY]]
                if trace is not None:
                    trace.record_rerank(
                        "failed (no scores; retrieval order kept)",
                        reranked,
                        chunks,
                        reason="reranking failed and this date-scan candidate was never judged",
                    )
            lap("rerank")
        elif trace is not None:
            trace.rerank["status"] = "disabled (reranking is off)"

        # 6. Diversify, then keep the best top_k. A recency question asks for a list of
        # items, so each page contributes one chunk and more items fit.
        max_per_source = settings.max_per_source
        if result.recency is not None:
            before = chunks
            chunks = order_by_date(chunks, result.recency, settings.recency_min_rerank_score)
            max_per_source = 1
            if trace is not None:
                trace.record_stage(
                    "order by date", before, chunks, "relevant dated items first, by date"
                )
        dropped: list | None = [] if trace is not None else None
        diversified = diversify(chunks, max_per_source, dropped=dropped)
        chunks = diversified[: settings.top_k]
        if trace is not None:
            trace.record_diversify(dropped, max_per_source)
            trace.record_top_k(diversified[settings.top_k :], settings.top_k)
        if result.recency is not None:
            # Each item is shown by one chunk; a lone "## Contact Us" would not even say
            # which event it is. Same document only, and its title, dates and scores kept.
            before = chunks
            chunks = await with_substance(self.store, self.profile.identity.site_id, chunks)
            if trace is not None:
                trace.record_stage(
                    "substance", before, chunks, "uninformative excerpt replaced (same document)"
                )
            if result.offerings is not None and result.offerings.named:
                # "The latest on lumi'k": each page's one excerpt should say what links it
                # to lumi'k (see offerings.py). Same page, same order, same dates.
                before = chunks
                chunks = await with_offering_mentions(
                    self.store,
                    self.profile.identity.site_id,
                    chunks,
                    result.offerings.named,
                    shown=lambda text: shorten(text, RECENCY_EXCERPT_CHARACTERS),
                )
                if trace is not None:
                    trace.record_stage(
                        "offering mentions",
                        before,
                        chunks,
                        "excerpt naming the offering (same page)",
                    )
        elif result.offerings is not None and result.offerings.named and chunks:
            # A named offering's definition must not lose its place to the page's other
            # excerpts (AIvia's did). Within the per-page cap; recency order is untouched.
            defining = [
                excerpt
                for item in result.offerings.named
                if (excerpt := await self._defining_excerpt(item)) is not None
            ]
            before = chunks
            chunks = with_defining_excerpts(
                chunks, defining, max_per_source=max_per_source, top_k=settings.top_k, scored=scored
            )
            if trace is not None:
                trace.record_stage(
                    "defining excerpts", before, chunks, "offering definitions kept in the list"
                )

        # 7. Optionally compress each chunk down to its relevant sentences.
        if settings.context_compression and chunks:
            before = chunks
            chunks = await compress(plan.standalone_question, chunks)
            lap("compress")
            if trace is not None:
                trace.record_stage("compress", before, chunks, "text reduced to relevant sentences")

        result.chunks = chunks
        if trace is not None:
            trace.record_final(chunks, timings)
        logger.info(
            "retrieved",
            extra={
                "fields": {
                    "queries": len(plan.search_queries),
                    "types": plan.content_types,
                    # Not "recency": that key is the recency step's timing (in `timings`).
                    "recency_sections": (
                        sorted(result.recency.section_ids) if result.recency else None
                    ),
                    "candidates": len(candidates),
                    "kept": len(chunks),
                    **timings,
                }
            },
        )
        return result

    async def _defining_excerpt(self, item: Offering) -> RetrievedChunk | None:
        if item.id not in self._defining:
            self._defining[item.id] = await defining_excerpt(
                self.store,
                self.profile.identity.site_id,
                [source.id for source in self.profile.content.sources],
                item,
            )
        return self._defining[item.id]

    async def _search_all(
        self, plan: QueryPlan, settings: Retrieval, trace: RetrievalTrace | None = None
    ) -> list[RetrievedChunk]:
        queries = plan.search_queries or [plan.standalone_question]
        dense_vectors = await embeddings().aembed_documents(queries)

        searches = []
        for query, dense in zip(queries, dense_vectors, strict=True):
            sparse = self.sparse.encode_query(query) if settings.hybrid_search else None
            searches.append(self._search(query, dense, sparse, settings, None, trace))
            if plan.content_types:
                # Soft metadata filter: an *extra* search restricted to the hinted types.
                searches.append(
                    self._search(query, dense, sparse, settings, list(plan.content_types), trace)
                )

        ranked_lists = await asyncio.gather(*searches)
        return reciprocal_rank_fusion(ranked_lists)

    async def _search(
        self, query, dense, sparse, settings: Retrieval, content_types, trace=None
    ) -> list[RetrievedChunk]:
        # Registered before the await, so search numbers follow the request order.
        record = (
            trace.new_search(
                query,
                content_types,
                settings.candidates_per_query,
                settings.min_score,
                dense,
                sparse,
            )
            if trace is not None
            else None
        )
        hits = await self.store.search(
            site_id=self.profile.identity.site_id,
            dense_vector=dense,
            sparse_vector=sparse,
            limit=settings.candidates_per_query,
            min_score=settings.min_score,
            content_types=content_types,
        )
        chunks = [
            RetrievedChunk.from_payload(hit.id, hit.score, hit.payload, query) for hit in hits
        ]
        if record is not None:
            trace.record_hits(record, chunks)
        return chunks


def reciprocal_rank_fusion(ranked_lists: list[list[RetrievedChunk]]) -> list[RetrievedChunk]:
    """
    Merge several ranked lists into one.

    Each list gives a chunk 1 / (RRF_K + rank) points; points add up across lists.
    A chunk found by several queries therefore rises to the top - agreement between
    different phrasings is strong evidence of relevance.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (RRF_K + rank)
            if chunk.id in chunks:
                known = chunks[chunk.id]
                for query in chunk.matched_queries:
                    if query not in known.matched_queries:
                        known.matched_queries.append(query)
            else:
                chunks[chunk.id] = chunk.model_copy(deep=True)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [
        chunks[cid].model_copy(update={"retrieval_score": round(scores[cid], 5)}) for cid in ordered
    ]


class KnowledgeBaseRetriever(BaseRetriever):
    """
    The same pipeline as a standard LangChain retriever, so it can be dropped into
    any LangChain chain:  `docs = await KnowledgeBaseRetriever(pipeline=r).ainvoke("question")`
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    pipeline: AdvancedRetriever

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[LangChainDocument]:
        result = await self.pipeline.retrieve(query)
        return [chunk.to_langchain() for chunk in result.chunks]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[LangChainDocument]:
        # Synchronous callers (scripts, notebooks) only: inside a running event loop
        # use `ainvoke` instead.
        result = asyncio.run(self.pipeline.retrieve(query))
        return [chunk.to_langchain() for chunk in result.chunks]
