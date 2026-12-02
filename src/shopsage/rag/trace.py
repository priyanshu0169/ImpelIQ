"""
Retrieval tracing: a read-only record of how one query travelled through the pipeline.

    plan ─► searches (fused, + dense / sparse channels) ─► cross-query RRF ─► rerank
         ─► order / diversify / top-k / excerpt substitution ─► context ─► citations

A `RetrievalTrace` is passed *optionally* into `AdvancedRetriever.retrieve` and
`Assistant.stream_turn`. When none is passed (the public API, or tracing switched off),
the pipeline runs exactly as before: every hook is guarded by `if trace is not None`.

What is recorded, and how honestly:

* Everything the pipeline computes anyway (plan, fused hits per search, RRF scores, rerank
  scores, which chunks each stage kept) is copied, never recomputed.
* Exclusion reasons are recorded only where the pipeline applies an explicit rule (the
  rerank limit and floor, duplicate text, the per-page cap, top-k, the context budget, the
  citation rules). Any other removal is recorded as "removed at stage X" with no reason.
* Dense and sparse candidates are not separable in the normal search: Qdrant fuses both
  legs inside one query. `record_channels()` re-runs each leg on its own, with the same
  query vectors, filter, limit and threshold - read-only, no new embeddings - *after* the
  turn, so timings and results are untouched. The view labels these lists as re-run.

Traces stay bounded: hit lists are capped by the search limit, chunk text is reduced to a
short snippet (configurable, 0 = none), and conversation history is never stored - only
the number of earlier turns. Query vectors are kept in memory for `record_channels()` and
are never serialised.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

# 1: retrieval trace. 2: + answer-generation lifecycle and timings ("generation").
# 3: + token usage with measurement type, and citation observability ("citations").
TRACE_VERSION = 3
NO_REASON = "reason not exposed by the pipeline"

# Lifecycle of one answer turn, as recorded in trace["generation"]["status"]:
#   not_started - the model was not called and the turn did not fail (no relevant context:
#                 the site's no-answer message was returned as configured)
#   in_progress - the turn has not ended yet (a trace saved mid-turn)
#   completed   - the model's stream ended normally (check `empty_output` before calling
#                 the answer successful)
#   failed      - an exception ended the turn; `failure_stage` says where
#   cancelled   - the task running the turn was cancelled (e.g. client disconnect, Stop)
#   interrupted - the consumer stopped reading events before the turn finished
GENERATION_STATUSES = (
    "not_started",
    "in_progress",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
)
FAILURE_STAGES = ("retrieval", "context", "prompt", "generation", "streaming")


MAX_ERROR_CHARACTERS = 200
_ERROR_REDACTIONS = (
    (re.compile(r"https?://\S+"), "<url>"),
    (re.compile(r"(?i)\bbearer\s+\S+"), "Bearer <secret>"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|token|password|passwd|secret|authorization)\b\s*[=:]\s*\S+"
        ),
        r"\1=<secret>",
    ),
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{8,}"), "<secret>"),
    (re.compile(r"\b[A-Za-z0-9_\-]{32,}\b"), "<redacted>"),  # long keys, tokens, ids
)


def safe_error_text(error: BaseException) -> str:
    """
    The exception type plus a short, redacted message for a trace: URLs, credentials,
    bearer tokens, key-like strings and personal data (emails, phone and card numbers)
    are removed, and the text is cut to MAX_ERROR_CHARACTERS.
    """
    name = type(error).__name__
    if isinstance(error, GeneratorExit):
        return name
    from shopsage.rag.privacy import redact_personal_data

    text = " ".join(str(error).split())
    for pattern, replacement in _ERROR_REDACTIONS:
        text = pattern.sub(replacement, text)
    text, _ = redact_personal_data(text)
    text = text[:MAX_ERROR_CHARACTERS]
    return f"{name}: {text}" if text else name


def error_category(error: BaseException) -> str:
    """A coarse, deterministic category from the exception *type* only (never its text)."""
    if isinstance(error, GeneratorExit):
        return "interrupted"
    names = [cls.__name__ for cls in type(error).__mro__]
    checks = (
        ("CancelledError", "cancelled"),
        ("RateLimitError", "rate_limited"),
        ("Timeout", "timeout"),
        ("TimeoutError", "timeout"),
        ("AuthenticationError", "auth"),
        ("PermissionDeniedError", "auth"),
        ("BadRequestError", "bad_request"),
        ("APIConnectionError", "connection"),
        ("ConnectError", "connection"),
        ("ConnectionError", "connection"),
        ("InternalServerError", "upstream_error"),
        ("APIStatusError", "upstream_error"),
    )
    for marker, category in checks:
        if any(marker in name for name in names):
            return category
    return "other"


@dataclass
class Hit:
    point_id: str
    rank: int
    score: float


@dataclass
class SearchRecord:
    """One search request: a query (optionally restricted to content types)."""

    number: int
    query: str
    content_types: list[str] | None
    limit: int
    min_score: float
    hybrid: bool  # a sparse (BM25) vector was sent, so Qdrant fused dense + sparse
    fused: list[Hit] = field(default_factory=list)
    dense: list[Hit] | None = None
    sparse: list[Hit] | None = None
    channels: str = "not recorded"
    # In memory only (for record_channels); never serialised.
    dense_vector: list[float] | None = field(default=None, repr=False)
    sparse_vector: Any = field(default=None, repr=False)

    def to_dict(self) -> dict:
        def hits(items):
            return (
                None if items is None else [[h.point_id, h.rank, round(h.score, 6)] for h in items]
            )

        return {
            "number": self.number,
            "query": self.query,
            "content_types": self.content_types,
            "limit": self.limit,
            "min_score": self.min_score,
            "hybrid": self.hybrid,
            "fused": hits(self.fused),
            "dense": hits(self.dense),
            "sparse": hits(self.sparse),
            "channels": self.channels,
        }


class RetrievalTrace:
    def __init__(
        self,
        question: str,
        *,
        source: str = "unspecified",
        snippet_chars: int = 160,
        history_turns: int = 0,
    ) -> None:
        self.trace_id = uuid.uuid4().hex[:12]
        self.created_at = datetime.now(UTC).isoformat(timespec="seconds")
        self.source = source
        self.question = question
        self.history_turns = history_turns
        self.snippet_chars = max(0, snippet_chars)
        self.status = "in progress"
        self.error: str | None = None
        self.settings: dict = {}
        self.planning: dict = {"status": "not reached"}
        self.searches: list[SearchRecord] = []
        self.fusion: list[dict] = []
        self.recency: dict | None = None
        self.offerings: dict | None = None
        self.rerank: dict = {"status": "not reached"}
        self.stages: list[dict] = []
        self.exclusions: list[dict] = []
        self.final: list[dict] = []
        self.context: dict | None = None
        self.outcome: str | None = None
        self.timings_ms: dict = {}
        self.channel_ms: int | None = None
        self.candidates: dict[str, dict] = {}
        self.generation: dict | None = None  # set by begin_turn() (answer turns only)
        self.citations: dict | None = None  # citation observability (answer turns only)
        self._usage: dict | None = None
        self._usage_chunks = 0
        self._marks: dict[str, float] = {}  # monotonic perf_counter() marks, in memory only

    # --- Candidates ------------------------------------------------------------------------

    def note(self, chunk) -> None:
        """Remember a chunk's source metadata (once), so lists can show titles and URLs."""
        if chunk.id in self.candidates:
            return
        text = chunk.text or ""
        self.candidates[chunk.id] = {
            "document_id": chunk.document_id,
            "title": chunk.title,
            "url": chunk.url,
            "content_type": chunk.content_type,
            "section": chunk.section,
            "published_date": chunk.published_date,
            "heading_path": chunk.heading_path,
            "snippet": text[: self.snippet_chars] if self.snippet_chars else "",
        }

    def note_payload(self, point_id: str, payload: dict) -> None:
        if point_id in self.candidates:
            return
        text = str(payload.get("text") or "")
        self.candidates[point_id] = {
            "document_id": payload.get("document_id", ""),
            "title": payload.get("title", ""),
            "url": payload.get("url"),
            "content_type": payload.get("content_type", ""),
            "section": payload.get("section"),
            "published_date": payload.get("published_date"),
            "heading_path": payload.get("heading_path", ""),
            "snippet": text[: self.snippet_chars] if self.snippet_chars else "",
        }

    def exclude(self, point_id: str, stage: str, reason: str = NO_REASON, **detail) -> None:
        if any(item["point_id"] == point_id and item["stage"] == stage for item in self.exclusions):
            return
        self.exclusions.append({"point_id": point_id, "stage": stage, "reason": reason, **detail})

    # --- Stages, in pipeline order ------------------------------------------------------------

    def record_settings(self, settings) -> None:
        keys = (
            "query_rewriting", "multi_query", "max_queries", "hybrid_search", "metadata_filtering",
            "candidates_per_query", "min_score", "reranking", "rerank_candidates",
            "min_rerank_score", "max_per_source", "top_k", "context_compression",
            "max_context_characters", "max_citations", "recency",
        )  # fmt: skip
        self.settings = {key: getattr(settings, key, None) for key in keys}

    def record_plan(self, question: str, plan) -> None:
        self.planning.update(
            {
                "standalone_question": plan.standalone_question,
                "rewritten": plan.standalone_question.strip() != question.strip(),
                "search_queries": list(plan.search_queries),
                "content_types": list(plan.content_types),
            }
        )

    def new_search(self, query, content_types, limit, min_score, dense, sparse) -> SearchRecord:
        record = SearchRecord(
            number=len(self.searches) + 1,
            query=query,
            content_types=list(content_types) if content_types else None,
            limit=limit,
            min_score=min_score,
            hybrid=bool(sparse is not None and getattr(sparse, "indices", None)),
            dense_vector=dense,
            sparse_vector=sparse,
        )
        self.searches.append(record)
        return record

    def record_hits(self, record: SearchRecord, chunks: Sequence) -> None:
        record.fused = [Hit(c.id, rank, c.retrieval_score) for rank, c in enumerate(chunks, 1)]
        for chunk in chunks:
            self.note(chunk)

    def record_fusion(self, candidates: Sequence) -> None:
        self.fusion = [
            {
                "point_id": c.id,
                "rrf_rank": rank,
                "rrf_score": c.retrieval_score,
                "matched_queries": list(c.matched_queries),
            }
            for rank, c in enumerate(candidates, 1)
        ]
        for chunk in candidates:
            self.note(chunk)

    def record_rerank_input(self, sent: Sequence, not_sent: Sequence, limit: int) -> None:
        fused_rank = {item["point_id"]: item["rrf_rank"] for item in self.fusion}
        self.rerank["sent"] = [
            {"point_id": c.id, "fused_rank": fused_rank.get(c.id), "fused_score": c.retrieval_score}
            for c in sent
        ]
        self.rerank["limit"] = limit
        for chunk in sent:
            self.note(chunk)
        for chunk in not_sent:
            self.exclude(
                chunk.id,
                "rerank limit",
                f"beyond the rerank candidate limit (rerankCandidates={limit})",
                fused_rank=fused_rank.get(chunk.id),
            )

    def record_rerank(self, status: str, scored: Sequence, kept: Sequence, floor=None, reason=None):
        self.rerank["status"] = status
        self.rerank["floor"] = floor
        self.rerank["order"] = [
            {"point_id": c.id, "rerank_rank": rank, "rerank_score": c.rerank_score}
            for rank, c in enumerate(scored, 1)
        ]
        kept_ids = {c.id for c in kept}
        for chunk in scored:
            if chunk.id not in kept_ids:
                if floor is not None:
                    score = chunk.rerank_score or 0
                    why = f"rerank score {score:g} below minRerankScore {floor:g}"
                else:
                    why = reason or NO_REASON
                self.exclude(chunk.id, "rerank", why, rerank_score=chunk.rerank_score)

    def record_stage(self, name: str, before: Sequence, after: Sequence, note: str = "") -> None:
        """What a stage did: reordered, substituted (same position, other chunk) or removed."""
        before_ids = [c.id for c in before]
        after_ids = [c.id for c in after]
        for chunk in after:
            self.note(chunk)
        substituted = []
        if len(before) == len(after):
            substituted = [
                {"from": b.id, "to": a.id}
                for b, a in zip(before, after, strict=True)
                if b.id != a.id and b.document_id == a.document_id
            ]
        swapped = {s["from"] for s in substituted} | {s["to"] for s in substituted}
        removed = [i for i in before_ids if i not in after_ids and i not in swapped]
        added = [i for i in after_ids if i not in before_ids and i not in swapped]
        self.stages.append(
            {
                "stage": name,
                "note": note,
                "reordered": before_ids != after_ids and sorted(before_ids) == sorted(after_ids),
                "substituted": substituted,
                "removed": removed,
                "added": added,
                "count_before": len(before_ids),
                "count_after": len(after_ids),
            }
        )
        for point_id in removed:
            self.exclude(point_id, name)

    def record_diversify(self, dropped: Iterable[tuple[Any, str]], max_per_source: int) -> None:
        for chunk, reason in dropped:
            self.exclude(chunk.id, "diversify", reason, max_per_source=max_per_source)

    def record_top_k(self, beyond: Sequence, top_k: int) -> None:
        for chunk in beyond:
            self.exclude(chunk.id, "top-k", f"beyond topK={top_k} after diversification")

    def record_final(self, chunks: Sequence, timings: dict) -> None:
        self.final = [
            {
                "point_id": c.id,
                "order": order,
                "retrieval_score": c.retrieval_score,
                "rerank_score": c.rerank_score,
            }
            for order, c in enumerate(chunks, 1)
        ]
        for chunk in chunks:
            self.note(chunk)
        self.timings_ms = dict(timings)

    def record_context(self, chunks: Sequence, used: Sequence, max_characters: int) -> None:
        used_ids = {c.id for c in used}
        for chunk in chunks:
            if chunk.id not in used_ids:
                self.exclude(
                    chunk.id,
                    "context budget",
                    f"did not fit maxContextCharacters={max_characters}",
                )
        self.context = {"used": [c.id for c in used], "max_characters": max_characters}

    def record_sources(self, sources: Sequence, notes: Iterable[tuple[str, str]]) -> None:
        if self.context is None:
            self.context = {}
        self.context["sources"] = [{"title": s.title, "url": s.url} for s in sources]
        self.context["not_cited"] = [{"point_id": pid, "reason": why} for pid, why in notes]

    # --- Answer generation (Assistant.stream_turn) ------------------------------------------
    #
    # Every mark is time.perf_counter() (monotonic). Timings are derived in to_dict():
    #   retrieval_ms          retrieval returned            - turn start
    #   context_ms            context and sources built     - context start
    #   prompt_ms             model messages assembled      - prompt start
    #   model_request_start_ms model stream requested       - turn start
    #   ttft_ms               first generated content       - model stream requested
    #   generation_ms         model stream ended (or failed) - model stream requested
    #   first_answer_event_ms first answer text event yielded - turn start (incl. the canned
    #                         no-answer text: what a visitor waits for)
    #   final_event_ms        last event yielded             - turn start
    #   total_ms              turn ended (any way)           - turn start
    # The dense/BM25 channel re-run (record_channels) happens after the turn and is never
    # part of these numbers.

    def begin_turn(self) -> None:
        self._marks = {"turn_start": time.perf_counter()}
        self.generation = {
            "status": "in_progress",
            "model_called": False,
            "model": None,
            "result": None,
            "failure_stage": None,
            "error_category": None,
            "error": None,
            "partial_answer": False,
            "empty_output": None,
            "content_chunks": 0,
            "answer_chars": 0,
            "finish_reason": None,
            "usage": None,
            "returned_to_caller": False,
            "timings_ms": {},
        }

    def mark(self, name: str, once: bool = False) -> None:
        if self.generation is None or (once and name in self._marks):
            return
        self._marks[name] = time.perf_counter()

    def generation_skipped(self, result: str) -> None:
        if self.generation is not None:
            self.generation.update(status="not_started", result=result)

    def generation_started(self, model: str | None) -> None:
        if self.generation is not None:
            self.generation.update(model_called=True, model=model)
            self.mark("model_request_start")

    def record_chunk(self, text: str) -> None:
        if self.generation is None:
            return
        if self.generation["content_chunks"] == 0:
            self.mark("first_token")
        self.generation["content_chunks"] += 1
        self.generation["answer_chars"] += len(text)
        self.generation["partial_answer"] = True

    def record_usage(self, usage: dict) -> None:
        """
        Provider-reported token usage from the answer stream's usage_metadata. Several
        chunks may carry usage (often a final chunk with no text); they are summed with
        LangChain's add_usage - exactly what merging the stream's chunks would give.
        Nothing is ever estimated here.
        """
        if self.generation is None or not usage:
            return
        from langchain_core.messages.ai import add_usage

        self._usage = add_usage(self._usage, usage) if self._usage else dict(usage)
        self._usage_chunks += 1

    def usage_record(self) -> dict:
        """reported (by the provider) or unavailable; never zero-filled, never estimated."""
        if not self._usage:
            reason = (
                "the provider did not report usage on this stream"
                if self.generation and self.generation.get("model_called")
                else "the answering model was not called"
            )
            return {
                "measurement": "unavailable",
                "source": reason,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "cached_input_tokens": None,
            }
        details = self._usage.get("input_token_details") or {}
        return {
            "measurement": "reported",
            "source": "provider usage_metadata on the answer stream (stream_usage=True)",
            "input_tokens": self._usage.get("input_tokens"),
            "output_tokens": self._usage.get("output_tokens"),
            "total_tokens": self._usage.get("total_tokens"),
            "cached_input_tokens": details.get("cache_read"),
            "usage_chunks": self._usage_chunks,
        }

    def record_citations(self, mapping: dict) -> None:
        self.citations = mapping

    def turn_finished(self, result: str, finish_reason: str | None = None) -> None:
        """The turn delivered every event and ended normally."""
        if self.generation is None:
            return
        self.mark("turn_end")
        gen = self.generation
        if gen["model_called"]:
            gen["status"] = "completed"
            gen["empty_output"] = gen["answer_chars"] == 0
            gen["finish_reason"] = finish_reason
        gen["result"] = result
        gen["partial_answer"] = False  # complete, not partial
        gen["returned_to_caller"] = True

    def turn_failed(self, stage: str, error: BaseException) -> None:
        if self.generation is None:
            return
        self.mark("turn_end")
        if "model_request_start" in self._marks and "generation_end" not in self._marks:
            self.mark("generation_end")
        category = error_category(error)
        status = {"cancelled": "cancelled", "interrupted": "interrupted"}.get(category, "failed")
        self.generation.update(
            status=status,
            failure_stage=stage,
            error_category=category,
            error=safe_error_text(error),
            result=self.generation["result"] or f"no answer ({status} at {stage})",
        )

    def generation_timings(self) -> dict:
        marks = self._marks

        def span(end: str, start: str) -> int | None:
            if end in marks and start in marks:
                return round((marks[end] - marks[start]) * 1000)
            return None

        timings = {
            "retrieval_ms": span("retrieval_done", "turn_start"),
            "context_ms": span("context_done", "context_start"),
            "prompt_ms": span("prompt_done", "prompt_start"),
            "model_request_start_ms": span("model_request_start", "turn_start"),
            "ttft_ms": span("first_token", "model_request_start"),
            "generation_ms": span("generation_end", "model_request_start"),
            "first_answer_event_ms": span("first_answer_event", "turn_start"),
            "final_event_ms": span("last_event", "turn_start"),
            "total_ms": span("turn_end", "turn_start"),
        }
        return {key: value for key, value in timings.items() if value is not None}

    # --- Channels (dense / sparse), after the turn ----------------------------------------

    async def record_channels(self, store, site_id: str) -> None:
        """
        Re-run each search's dense and sparse legs separately (same vectors, filter, limit,
        threshold). Read-only; no embedding calls. Call it after the turn finished.
        """
        started = time.perf_counter()
        for record in self.searches:
            if record.dense_vector is None:
                record.channels = "not recorded (no query vector)"
                continue
            try:
                dense, sparse = await store.search_channels(
                    site_id=site_id,
                    dense_vector=record.dense_vector,
                    sparse_vector=record.sparse_vector if record.hybrid else None,
                    limit=record.limit,
                    min_score=record.min_score,
                    content_types=record.content_types,
                )
            except Exception as error:  # noqa: BLE001 - a trace must never break a request
                record.channels = f"failed: {type(error).__name__}"
                continue
            record.dense = [Hit(h.id, rank, h.score) for rank, h in enumerate(dense, 1)]
            for hit in dense:
                self.note_payload(hit.id, hit.payload)
            if sparse is None:
                record.channels = "dense only (hybrid search off, or no BM25 terms in the query)"
            else:
                record.sparse = [Hit(h.id, rank, h.score) for rank, h in enumerate(sparse, 1)]
                for hit in sparse:
                    self.note_payload(hit.id, hit.payload)
                record.channels = "recorded (each leg re-run separately with the same vectors)"
        self.channel_ms = round((time.perf_counter() - started) * 1000)
        self.forget_vectors()

    def forget_vectors(self) -> None:
        for record in self.searches:
            record.dense_vector = None
            record.sparse_vector = None

    # --- End states ---------------------------------------------------------------------------

    def finish(self, outcome: str | None = None) -> None:
        if outcome is not None:
            self.outcome = outcome
        if self.status == "in progress":
            self.status = "complete"

    def fail(self, error: BaseException) -> None:
        self.status = "failed"
        self.error = safe_error_text(error)
        self.forget_vectors()

    # --- Serialisation ------------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "trace_version": TRACE_VERSION,
            "trace_id": self.trace_id,
            "created_at": self.created_at,
            "source": self.source,
            "status": self.status,
            "error": self.error,
            "question": self.question,
            "history_turns": self.history_turns,
            "outcome": self.outcome,
            "settings": self.settings,
            "planning": self.planning,
            "searches": [record.to_dict() for record in self.searches],
            "fusion": self.fusion,
            "recency": self.recency,
            "offerings": self.offerings,
            "rerank": self.rerank,
            "stages": self.stages,
            "exclusions": self.exclusions,
            "final": self.final,
            "context": self.context,
            "timings_ms": self.timings_ms,
            "channel_ms": self.channel_ms,
            "generation": (
                {
                    **self.generation,
                    "usage": self.usage_record(),
                    "timings_ms": self.generation_timings(),
                }
                if self.generation is not None
                else None
            ),
            "citations": self.citations,
            "candidates": self.candidates,
        }


# --- Reading a saved trace -------------------------------------------------------------------


def channel_of(trace: dict, point_id: str) -> str:
    """dense / sparse / dense + sparse / neither, from the recorded channel lists."""
    searches = trace.get("searches") or []
    recorded = [s for s in searches if s.get("dense") is not None]
    if not recorded:
        return "channels not recorded"
    in_dense = any(point_id in {h[0] for h in s.get("dense") or []} for s in recorded)
    in_sparse = any(point_id in {h[0] for h in s.get("sparse") or []} for s in recorded)
    if in_dense and in_sparse:
        return "dense + sparse"
    if in_dense:
        return "dense"
    if in_sparse:
        return "sparse"
    return "neither channel's top list"


def best_ranks(trace: dict, point_id: str) -> tuple[int | None, int | None]:
    """The best (lowest) dense and sparse rank of a candidate across all searches."""
    dense = [
        h[1]
        for s in trace.get("searches") or []
        for h in (s.get("dense") or [])
        if h[0] == point_id
    ]
    sparse = [
        h[1]
        for s in trace.get("searches") or []
        for h in (s.get("sparse") or [])
        if h[0] == point_id
    ]
    return (min(dense) if dense else None, min(sparse) if sparse else None)


def status_of(trace: dict, point_id: str) -> str:
    """Where a candidate ended up: selected, excluded (with stage), or not tracked."""
    final_ids = [item["point_id"] for item in trace.get("final") or []]
    context = trace.get("context") or {}
    used = context.get("used")
    exclusions = [e for e in trace.get("exclusions") or [] if e["point_id"] == point_id]
    if point_id in final_ids:
        if used is not None and point_id not in used:
            return "selected, not in context"
        return "selected"
    if exclusions:
        return f"excluded at {exclusions[-1]['stage']}"
    for stage in trace.get("stages") or []:
        if any(s["from"] == point_id for s in stage.get("substituted") or []):
            return f"replaced at {stage['stage']}"
    return "not selected"
