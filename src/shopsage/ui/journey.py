"""
The visual journey of one saved trace: how a question travelled through retrieval, and
what happened between the retrieved context and the answer.

Pure functions: a trace dict in, HTML out. Every number is read from the trace; a stage
that left no record is shown as skipped or not reached, never filled in. Two kinds of
data are kept visibly apart:

* captured      - recorded while the request ran (plan, fused candidates per search, the
                  pipeline's fusion, reranking, selection, context, generation, citations);
* reconstructed - the dense and BM25 candidate lists, which are re-run separately after
                  the turn (same vectors, filter, limit, threshold) so both channels can be
                  inspected. They are diagnostic, not the original Qdrant output of the turn.

Stages appear in the order the pipeline runs them (see rag/retriever.py): planning
(rewriting, multi-query, content-type hints) -> per-query search (dense + BM25, filtered
by content type) -> fusion -> recency (only for "latest" questions) -> reranking ->
diversity and top-K -> compression (optional) -> final context.
"""

from __future__ import annotations

from html import escape

from shopsage.rag.trace import channel_of, status_of
from shopsage.ui import components as ui

CAPTURED = ("Captured", "ss-ok")
RECONSTRUCTED = ("Reconstructed after the turn", "ss-violet")
SKIPPED_OFF = ("Skipped · turned off", "ss-neutral")
NOT_REACHED = ("Not reached", "ss-neutral")
NOT_RECORDED = ("Not recorded", "ss-neutral")
ROWS_SHOWN = 10


def _chip(pair: tuple[str, str]) -> str:
    return ui.chip(*pair)


def _setting(trace: dict, key: str):
    """A setting recorded with the trace (None when the trace predates it)."""
    return (trace.get("settings") or {}).get(key)


def _ms(trace: dict, key: str) -> str:
    value = (trace.get("timings_ms") or {}).get(key)
    return ui.format_ms(value) if isinstance(value, int | float) else ""


def _source_cell(trace: dict, point_id: str) -> str:
    meta = (trace.get("candidates") or {}).get(point_id) or {}
    title = meta.get("title") or "(untitled)"
    where = meta.get("url") or meta.get("content_type") or ""
    small = f'<span class="ss-small">{escape(where)}</span>' if where else ""
    return f"<b>{escape(title)}</b>{small}"


def _status_cell(trace: dict, point_id: str) -> str:
    status = status_of(trace, point_id)
    css = (
        "ss-ok"
        if status == "selected"
        else "ss-warn"
        if status.startswith("selected")
        else "ss-neutral"
    )
    return ui.chip(status, css)


def _mini_table(head: list[str], rows: list[list[str]], numeric: set[int] = frozenset()) -> str:
    if not rows:
        return '<p class="ss-muted">Nothing was recorded at this stage.</p>'
    th = "".join(
        f'<th class="num">{escape(h)}</th>' if i in numeric else f"<th>{escape(h)}</th>"
        for i, h in enumerate(head)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="num">{cell}</td>' if i in numeric else f"<td>{cell}</td>"
            for i, cell in enumerate(row)
        )
        + "</tr>"
        for row in rows
    )
    return f'<div class="ss-table-wrap"><table class="ss-table"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _more(total: int, shown: int) -> str:
    if total <= shown:
        return ""
    return (
        f'<p class="ss-small-note">Showing the top {shown} of {total}. Every row is in the '
        "numbered technical sections below.</p>"
    )


def _unique_hits(trace: dict, channel: str) -> tuple[int, bool]:
    """(distinct candidates across searches, whether the channel was recorded at all)."""
    searches = trace.get("searches") or []
    recorded = [s for s in searches if s.get(channel) is not None]
    ids = {hit[0] for s in recorded for hit in s.get(channel) or []}
    return len(ids), bool(recorded)


def _failed(trace: dict) -> bool:
    return trace.get("status") == "failed" or bool(trace.get("error"))


# --- Retrieval stages ------------------------------------------------------------------------------


def _question_stage(trace: dict) -> str:
    turns = trace.get("history_turns") or 0
    body = ui.kv(
        [
            ("Question", escape(trace.get("question", ""))),
            (
                "Conversation context",
                f"{turns} earlier turn(s) were available to the planner (their content is not stored)"
                if turns
                else "None: this was the first message of the conversation",
            ),
            ("Recorded from", escape(str(trace.get("source") or "n/a"))),
        ]
    )
    return ui.stage(
        "Visitor question",
        "The message exactly as it was asked.",
        body,
        icon_name="user",
        state="ok",
        chips=_chip(CAPTURED),
    )


def _planning_status(trace: dict) -> str:
    return str((trace.get("planning") or {}).get("status") or "not recorded")


def _rewrite_stage(trace: dict) -> str:
    plan = trace.get("planning") or {}
    status = _planning_status(trace)
    enabled = _setting(trace, "query_rewriting")
    what = "Turns a follow-up such as “and in Europe?” into a question that makes sense on its own."
    timing = f"{_ms(trace, 'plan')} (one planner call)" if _ms(trace, "plan") else ""
    if enabled is False:
        body = ui.note(
            "Query rewriting was switched off for this request, so the question was searched as asked."
        )
        return ui.stage(
            "Query rewriting",
            what,
            body,
            icon_name="pencil",
            state="skipped",
            chips=_chip(SKIPPED_OFF),
        )
    if status.startswith("failed"):
        body = ui.note(escape(f"The planner failed: {status}."), "warn")
        return ui.stage(
            "Query rewriting", what, body, icon_name="pencil", state="warn",
            chips=ui.chip("Fell back to the original question", "ss-warn"), time=timing,
        )  # fmt: skip
    if status in ("not reached", "not recorded") or "standalone_question" not in plan:
        state = "failed" if _failed(trace) and status == "not reached" else "skipped"
        body = '<p class="ss-muted">The planner left no record for this request.</p>'
        return ui.stage(
            "Query rewriting",
            what,
            body,
            icon_name="pencil",
            state=state,
            chips=_chip(NOT_REACHED if status == "not reached" else NOT_RECORDED),
        )
    if status.startswith("skipped"):
        body = ui.note(escape(status.capitalize()))
        return ui.stage(
            "Query rewriting",
            what,
            body,
            icon_name="pencil",
            state="skipped",
            chips=_chip(SKIPPED_OFF),
        )
    rewritten = bool(plan.get("rewritten"))
    body = ui.kv(
        [
            ("Asked", escape(trace.get("question", ""))),
            ("Searched as", escape(plan.get("standalone_question", ""))),
            (
                "Result",
                "Rewritten so it stands on its own"
                if rewritten
                else "Already clear: kept unchanged",
            ),
        ]
    )
    chips = ui.chip(
        "Rewritten" if rewritten else "Unchanged", "ss-info" if rewritten else "ss-neutral"
    )
    return ui.stage(
        "Query rewriting", what, body, icon_name="pencil", state="ok",
        chips=chips + " " + _chip(CAPTURED), time=timing,
    )  # fmt: skip


def _multi_query_stage(trace: dict) -> str:
    plan = trace.get("planning") or {}
    queries = plan.get("search_queries") or []
    enabled = _setting(trace, "multi_query")
    what = "Searches several phrasings of the question, so one unlucky wording does not miss the answer."
    if enabled is False:
        body = ui.note("Multi-query was switched off: one search query was used.")
        listing = "".join(f'<div class="ss-query">{escape(q)}</div>' for q in queries)
        body += f'<div class="ss-queries">{listing}</div>' if listing else ""
        return ui.stage(
            "Multi-query generation",
            what,
            body,
            icon_name="split",
            state="skipped",
            chips=_chip(SKIPPED_OFF),
            io=f"{len(queries)} query" if queries else "",
        )
    if not queries:
        state = "failed" if _failed(trace) else "skipped"
        return ui.stage(
            "Multi-query generation",
            what,
            '<p class="ss-muted">No search query was recorded.</p>',
            icon_name="split",
            state=state,
            chips=_chip(NOT_REACHED),
        )
    listing = "".join(
        f'<div class="ss-query"><span class="ss-muted">Query {i}</span> · {escape(q)}</div>'
        for i, q in enumerate(queries, 1)
    )
    suggested = plan.get("planner_queries") or []
    extra = ""
    if suggested and suggested != queries:
        extra = ui.note(
            "The planner suggested "
            + escape(" | ".join(suggested))
            + " before the settings (maximum queries) were applied."
        )
    limit = _setting(trace, "max_queries")
    return ui.stage(
        "Multi-query generation",
        what,
        f'<div class="ss-queries">{listing}</div>{extra}',
        icon_name="split",
        state="ok",
        chips=_chip(CAPTURED),
        io=f"1 question → {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}"
        + (f" (max {limit})" if limit else ""),
    )


def _filter_stage(trace: dict) -> str:
    plan = trace.get("planning") or {}
    types = plan.get("content_types") or []
    enabled = _setting(trace, "metadata_filtering")
    what = "Limits some searches to the content types the question is about, such as case studies or events. Applied inside each search."
    if enabled is False:
        body = ui.note("Metadata filtering was switched off: every search covered all content.")
        return ui.stage(
            "Metadata filtering",
            what,
            body,
            icon_name="filter",
            state="skipped",
            chips=_chip(SKIPPED_OFF),
        )
    searches = trace.get("searches") or []
    filtered = [s for s in searches if s.get("content_types")]
    if not types and not filtered:
        body = (
            '<p class="ss-muted">No content-type filter was applied: the planner did not name a '
            "content type, so every search covered all content.</p>"
        )
        return ui.stage(
            "Metadata filtering",
            what,
            body,
            icon_name="filter",
            state="skipped",
            chips=ui.chip("Not applied", "ss-neutral"),
        )
    rows = [
        [
            str(s.get("number")),
            escape(s.get("query", "")),
            escape(", ".join(s.get("content_types") or []) or "all content"),
        ]
        for s in searches
    ]
    body = ui.kv([("Content types named", escape(", ".join(types) or "none"))]) + _mini_table(
        ["Search", "Query", "Restricted to"], rows, {0}
    )
    return ui.stage(
        "Metadata filtering", what, body, icon_name="filter", state="ok",
        chips=_chip(CAPTURED), io=f"{len(filtered)} of {len(searches)} searches filtered",
    )  # fmt: skip


def _channel_stage(trace: dict, channel: str) -> str:
    dense = channel == "dense"
    title = "Dense retrieval · meaning" if dense else "Sparse retrieval · keywords (BM25)"
    what = (
        "Finds passages whose meaning is close to each query, even when the words differ."
        if dense
        else "Finds passages that contain the query's exact words; good for names, products and acronyms."
    )
    icon_name = "target" if dense else "search"
    searches = trace.get("searches") or []
    if not dense and _setting(trace, "hybrid_search") is False:
        body = ui.note("Hybrid search was switched off: only meaning-based (dense) search ran.")
        return ui.stage(
            title, what, body, icon_name=icon_name, state="skipped", chips=_chip(SKIPPED_OFF)
        )
    if not searches:
        state = "failed" if _failed(trace) else "skipped"
        return ui.stage(
            title,
            what,
            '<p class="ss-muted">No search ran for this request.</p>',
            icon_name=icon_name,
            state=state,
            chips=_chip(NOT_REACHED),
        )
    count, recorded = _unique_hits(trace, channel)
    if not recorded:
        reason = next((s.get("channels") for s in searches if s.get("channels")), "")
        body = ui.note(
            "This channel's own candidate list was not recorded for this trace"
            + (f" ({escape(str(reason))})" if reason else "")
            + ". The fused results of each search (captured) are under Hybrid fusion."
        )
        return ui.stage(
            title, what, body, icon_name=icon_name, state="skipped", chips=_chip(NOT_RECORDED)
        )
    parts = [
        ui.note(
            "<b>Reconstructed diagnostic data.</b> After the turn finished, this channel was re-run "
            "on its own with each query's original vector, filter, limit and threshold (read-only, "
            "no new embedding). It shows what this channel finds; it is <b>not</b> the original "
            "candidate output of the request.",
            "violet",
        )
    ]
    for search in searches:
        hits = search.get(channel)
        if hits is None:
            continue
        rows = [
            [
                str(rank),
                _source_cell(trace, pid),
                f"{score:.4f}" if isinstance(score, float) else escape(str(score)),
                _status_cell(trace, pid),
            ]
            for pid, rank, score in hits[:ROWS_SHOWN]
        ]
        floor = (
            f" · similarity floor {search.get('min_score')}"
            if dense and search.get("min_score") is not None
            else ""
        )
        parts.append(
            f'<p class="ss-small-note"><b>Search {search.get("number")}</b> · “{escape(search.get("query", ""))}” · '
            f"{len(hits)} found (limit {search.get('limit')}){floor}</p>"
            + _mini_table(
                ["Rank", "Source", "Cosine" if dense else "BM25", "Where it ended"], rows, {0, 2}
            )
            + _more(len(hits), ROWS_SHOWN)
        )
    return ui.stage(
        title, what, "".join(parts), icon_name=icon_name, state="ok",
        chips=_chip(RECONSTRUCTED), io=f"{count} distinct passages",
    )  # fmt: skip


def _fusion_stage(trace: dict) -> str:
    fusion = trace.get("fusion") or []
    hybrid = _setting(trace, "hybrid_search") is not False
    title = "Hybrid fusion" if hybrid else "Result fusion"
    what = (
        "Merges the meaning and keyword results of every query into one ranked list (Reciprocal Rank Fusion)."
        if hybrid
        else "Merges the results of every query into one ranked list (Reciprocal Rank Fusion)."
    )
    timing = _ms(trace, "search")
    timing = f"{timing} (search + fusion)" if timing else ""
    if not fusion:
        state = "failed" if _failed(trace) else "warn" if trace.get("searches") else "skipped"
        text = (
            "Search returned no candidate above the floors."
            if trace.get("searches")
            else "No search results were recorded."
        )
        return ui.stage(
            title,
            what,
            f'<p class="ss-muted">{text}</p>',
            icon_name="merge",
            state=state,
            chips=_chip(CAPTURED if trace.get("searches") else NOT_REACHED),
            io="0 candidates",
            time=timing,
        )
    rows = [
        [
            str(item["rrf_rank"]),
            _source_cell(trace, item["point_id"]),
            f"{item['rrf_score']:.5f}" if isinstance(item.get("rrf_score"), float) else "n/a",
            escape(channel_of(trace, item["point_id"])),
            str(len(item.get("matched_queries") or [])),
            _status_cell(trace, item["point_id"]),
        ]
        for item in fusion[:ROWS_SHOWN]
    ]
    pages = {
        ((trace.get("candidates") or {}).get(item["point_id"]) or {}).get("url") or item["point_id"]
        for item in fusion
    }
    body = (
        ui.note(
            "Captured during the request. “Found by” is read from the reconstructed channel lists "
            "and only says which channel's own top list also contains the passage."
        )
        + _mini_table(
            ["Rank", "Source", "RRF score", "Found by", "Queries", "Where it ended"],
            rows,
            {0, 2, 4},
        )
        + _more(len(fusion), ROWS_SHOWN)
    )
    return ui.stage(
        title, what, body, icon_name="merge", state="ok", chips=_chip(CAPTURED),
        io=f"{len(fusion)} candidates · {len(pages)} pages", time=timing,
    )  # fmt: skip


def _recency_stage(trace: dict) -> str | None:
    recency = trace.get("recency")
    if not recency:
        return None
    dated = recency.get("dated_candidates") or []
    active = recency.get("active")
    body = ui.kv(
        [
            ("Question type", escape(str(recency.get("mode") or "n/a"))),
            ("Sections", escape(", ".join(recency.get("sections") or []) or "none")),
            ("Newest dated items added", f"{len(dated):,}"),
            ("Applied", "yes" if active else "no: the index has no dates for these sections"),
        ]
    )
    return ui.stage(
        "Recency", "For questions about the latest or upcoming items: adds the newest dated documents and orders relevant ones by date.",
        body, icon_name="calendar", state="ok" if active else "skipped", chips=_chip(CAPTURED),
        io=f"+{len(dated)} dated", time=_ms(trace, "recency"),
    )  # fmt: skip


def _rerank_stage(trace: dict) -> str:
    rerank = trace.get("rerank") or {}
    status = str(rerank.get("status") or "not reached")
    what = "An AI model reads each candidate and scores 0-10 how well it answers the question; low scores are dropped."
    sent = rerank.get("sent") or []
    order = rerank.get("order") or []
    floor = rerank.get("floor")
    beyond = [e for e in trace.get("exclusions") or [] if e.get("stage") == "rerank limit"]
    if status.startswith("disabled"):
        body = ui.note("LLM reranking was switched off: candidates kept their fusion order.")
        return ui.stage(
            "Reranking",
            what,
            body,
            icon_name="sort",
            state="skipped",
            chips=_chip(SKIPPED_OFF),
            io=f"{len(sent)} candidates passed through" if sent else "",
        )
    if status == "not reached":
        state = "failed" if _failed(trace) and trace.get("fusion") else "skipped"
        return ui.stage(
            "Reranking",
            what,
            '<p class="ss-muted">Reranking was not reached.</p>',
            icon_name="sort",
            state=state,
            chips=_chip(NOT_REACHED),
        )
    kept = (
        [o for o in order if (o.get("rerank_score") or 0) >= floor] if floor is not None else order
    )
    dropped = len(order) - len(kept)
    rows = []
    for item in order[:ROWS_SHOWN]:
        score = item.get("rerank_score")
        shown = "n/a" if score is None else f"{score:g} / 10"
        bar = ui.meter(
            score / 10 if isinstance(score, int | float) else None,
            "ratio",
            "ok" if floor is None or (score or 0) >= floor else "bad",
        )
        rows.append(
            [
                str(item["rerank_rank"]),
                _source_cell(trace, item["point_id"]),
                f"{shown}{bar}",
                _status_cell(trace, item["point_id"]),
            ]
        )
    failed = status.startswith("failed")
    intro = ui.kv(
        [
            ("Status", escape(status)),
            (
                "Sent to the reranker",
                f"{len(sent):,} (limit {escape(str(rerank.get('limit', 'n/a')))})",
            ),
            (
                "Relevance floor",
                "n/a" if floor is None else f"{floor:g} / 10: lower scores are dropped",
            ),
            ("Left out before reranking", f"{len(beyond):,} candidate(s) beyond the limit"),
        ]
    )
    body = (
        intro
        + _mini_table(["Rank", "Source", "Relevance", "Where it ended"], rows, {0})
        + _more(len(order), ROWS_SHOWN)
    )
    return ui.stage(
        "Reranking", what, body, icon_name="sort", state="warn" if failed else "ok",
        chips=ui.chip("Failed: fusion order kept", "ss-warn") if failed else _chip(CAPTURED),
        io=f"{len(sent)} scored → {len(kept)} kept" + (f" · {dropped} dropped" if dropped else ""),
        time=_ms(trace, "rerank"),
    )  # fmt: skip


def _selection_stage(trace: dict) -> str:
    exclusions = trace.get("exclusions") or []
    diversify = [e for e in exclusions if e.get("stage") == "diversify"]
    top_k = [e for e in exclusions if e.get("stage") == "top-k"]
    others = [s for s in trace.get("stages") or [] if s.get("stage") != "compress"]
    final = trace.get("final") or []
    k = _setting(trace, "top_k")
    per_page = _setting(trace, "max_per_source")
    what = "Keeps a few passages per page so one page cannot crowd out the rest, then keeps the best K."
    if not final and not diversify and not top_k:
        state = "failed" if _failed(trace) and trace.get("fusion") else "skipped"
        return ui.stage(
            "Diversity and top-K",
            what,
            '<p class="ss-muted">Nothing reached this step.</p>',
            icon_name="layers",
            state=state,
            chips=_chip(NOT_REACHED),
        )
    rows = [
        [
            _source_cell(trace, e["point_id"]),
            escape(e.get("stage", "")),
            escape(e.get("reason", "")),
        ]
        for e in (diversify + top_k)[:ROWS_SHOWN]
    ]
    stage_lines = "".join(
        f"<li><b>{escape(s.get('stage', ''))}</b> ({escape(s.get('note') or '')}): "
        f"{s.get('count_before')} → {s.get('count_after')} passages"
        + (
            f"; {len(s['substituted'])} excerpt(s) replaced by another excerpt of the same page"
            if s.get("substituted")
            else ""
        )
        + ("; reordered" if s.get("reordered") else "")
        + "</li>"
        for s in others
    )
    body = ui.kv(
        [
            ("Per-page limit", escape(str(per_page or "n/a"))),
            ("Keep the best (top K)", escape(str(k or "n/a"))),
            ("Removed as repeats of a page", f"{len(diversify):,}"),
            ("Removed beyond top K", f"{len(top_k):,}"),
        ]
    ) + (
        _mini_table(["Source", "Step", "Why it was removed"], rows)
        + _more(len(diversify) + len(top_k), ROWS_SHOWN)
        if rows
        else ""
    )
    if stage_lines:
        body += ui.section_title("Other adjustments") + f"<ul>{stage_lines}</ul>"
    return ui.stage(
        "Diversity and top-K", what, body, icon_name="layers", state="ok", chips=_chip(CAPTURED),
        io=f"{len(diversify) + len(top_k)} removed",
    )  # fmt: skip


def _compression_stage(trace: dict) -> str | None:
    enabled = _setting(trace, "context_compression")
    what = "Shortens each passage to the sentences relevant to the question (one extra AI call)."
    if enabled is None:
        return None
    if not enabled:
        body = ui.note("Context compression was off: passages were used in full.")
        return ui.stage(
            "Context compression",
            what,
            body,
            icon_name="scissors",
            state="skipped",
            chips=_chip(SKIPPED_OFF),
        )
    stage = next((s for s in trace.get("stages") or [] if s.get("stage") == "compress"), None)
    if stage is None:
        return ui.stage(
            "Context compression",
            what,
            '<p class="ss-muted">Compression did not run (nothing was selected, or it was not reached).</p>',
            icon_name="scissors",
            state="skipped",
            chips=_chip(NOT_REACHED),
        )
    body = ui.kv(
        [
            ("Passages", f"{stage.get('count_before')} → {stage.get('count_after')}"),
            ("Note", escape(stage.get("note") or "")),
        ]
    )
    return ui.stage(
        "Context compression",
        what,
        body,
        icon_name="scissors",
        state="ok",
        chips=_chip(CAPTURED),
        time=_ms(trace, "compress"),
    )


def _final_stage(trace: dict) -> str:
    final = trace.get("final") or []
    context = trace.get("context") or {}
    used = context.get("used")
    what = "The passages handed to the answering model, best first."
    if not final:
        if _failed(trace):
            return ui.stage(
                "Final context",
                what,
                '<p class="ss-muted">The request stopped before a context was selected.</p>',
                icon_name="package",
                state="failed",
                chips=_chip(NOT_REACHED),
            )
        if not trace.get("fusion") and not trace.get("searches"):
            return ui.stage(
                "Final context",
                what,
                '<p class="ss-muted">No selection was recorded for this request.</p>',
                icon_name="package",
                state="skipped",
                chips=_chip(NOT_REACHED),
            )
        body = ui.note(
            "Nothing cleared the relevance floors, so no passage was selected. For an answer "
            "turn this means the fixed no-answer message was sent and the model was not called.",
            "warn",
        )
        return ui.stage(
            "Final context",
            what,
            body,
            icon_name="package",
            state="warn",
            chips=_chip(CAPTURED),
            io="0 passages",
        )
    rows = [
        [
            str(item["order"]),
            _source_cell(trace, item["point_id"]),
            "n/a" if item.get("rerank_score") is None else f"{item['rerank_score']:g} / 10",
            "n/a"
            if used is None
            else ("yes" if item["point_id"] in used else "no: over the budget"),
        ]
        for item in final
    ]
    budget = [e for e in trace.get("exclusions") or [] if e.get("stage") == "context budget"]
    pages = len(
        {
            ((trace.get("candidates") or {}).get(i["point_id"]) or {}).get("url") or i["point_id"]
            for i in final
        }
    )
    intro = ""
    if context.get("max_characters"):
        intro = ui.kv(
            [
                ("Context budget", f"{context['max_characters']:,} characters"),
                ("Did not fit", f"{len(budget):,} passage(s)"),
            ]
        )
    io = f"{len(final)} passages · {pages} pages"
    if used is not None:
        io += f" · {len(used)} in context"
    return ui.stage(
        "Final context", what, intro + _mini_table(["Order", "Source", "Relevance", "Given to the model"], rows, {0}),
        icon_name="package", state="ok", chips=_chip(CAPTURED), io=io,
    )  # fmt: skip


def retrieval_glance(trace: dict) -> str:
    """The journey in one row of numbers, from the question to the passages selected."""
    plan = trace.get("planning") or {}
    queries = len(plan.get("search_queries") or [])
    rerank = trace.get("rerank") or {}
    context = trace.get("context") or {}
    steps = [
        ("1", "question asked", False),
        (f"{queries}" if queries else "n/a", "search queries", False),
        (f"{len(trace.get('fusion') or [])}", "candidates found", False),
        (
            f"{len(rerank.get('sent') or [])}" if rerank.get("sent") is not None else "n/a",
            "sent to reranking",
            False,
        ),
        (f"{len(trace.get('final') or [])}", "passages selected", True),
    ]
    if context.get("sources") is not None:
        steps.append((f"{len(context.get('sources') or [])}", "sources shown", False))
    return ui.flow(steps)


def retrieval_journey(trace: dict) -> str:
    """Every retrieval stage present in the trace, as expandable cards in pipeline order."""
    stages = [
        _question_stage(trace),
        _rewrite_stage(trace),
        _multi_query_stage(trace),
        _filter_stage(trace),
        _channel_stage(trace, "dense"),
        _channel_stage(trace, "sparse"),
        _fusion_stage(trace),
        _recency_stage(trace),
        _rerank_stage(trace),
        _selection_stage(trace),
        _compression_stage(trace),
        _final_stage(trace),
    ]
    legend = (
        '<div class="ss-legend"><span>'
        + _chip(CAPTURED)
        + " recorded while the request ran</span><span>"
        + _chip(RECONSTRUCTED)
        + " re-run afterwards for diagnosis</span><span>"
        + ui.chip("Skipped", "ss-neutral")
        + " switched off, not applicable or not reached</span></div>"
    )
    return (
        ui.section_title(
            "Retrieval journey",
            "how the question became the passages the model read · open any step for details",
        )
        + legend
        + ui.journey(_first_failure_only([s for s in stages if s]))
    )


def _first_failure_only(stages: list[str]) -> list[str]:
    """A failed request marks the first stage it did not reach; later ones are just skipped."""
    out, seen = [], False
    for html in stages:
        if 'class="ss-stage failed"' in html:
            if seen:
                html = html.replace('class="ss-stage failed"', 'class="ss-stage skipped"', 1)
            seen = True
        out.append(html)
    return out


# --- Answer stages ------------------------------------------------------------------------------------


def _gen_ms(gen: dict, key: str) -> str:
    value = (gen.get("timings_ms") or {}).get(key)
    return ui.format_ms(value) if isinstance(value, int | float) else ""


def _tokens(usage: dict | None, key: str) -> str:
    if not isinstance(usage, dict) or "measurement" not in usage:
        return "not recorded"
    value = usage.get(key)
    return "Unavailable" if value is None else f"{value:,}"


def answer_glance(trace: dict, gen: dict) -> str:
    context = trace.get("context") or {}
    usage = gen.get("usage") if isinstance(gen.get("usage"), dict) else None
    out = usage.get("output_tokens") if usage else None
    mapping = trace.get("citations") if isinstance(trace.get("citations"), dict) else {}
    summary = (mapping or {}).get("summary") or {}
    recorded = bool(mapping) and mapping.get("status") == "recorded"
    return ui.flow(
        [
            (f"{len(trace.get('final') or [])}", "passages retrieved", False),
            (
                f"{len(context.get('used') or [])}" if context else "n/a",
                "excerpts given to the model",
                False,
            ),
            (_gen_ms(gen, "first_answer_event_ms") or "n/a", "until the first words", True),
            (f"{out:,}" if isinstance(out, int) else "n/a", "output tokens (reported)", False),
            (f"{summary.get('cited_sources', 0)}" if recorded else "n/a", "sources linked", False),
        ]
    )


def answer_journey(trace: dict, gen: dict) -> str:
    """Retrieved context -> selection -> prompt -> generation -> citations -> outcome."""
    from shopsage.ui.answer_tab import answer_state  # local: answer_tab imports this module

    context = trace.get("context") or {}
    final = trace.get("final") or []
    used = context.get("used") or []
    status = gen.get("status")
    model_called = bool(gen.get("model_called"))
    outcome = trace.get("outcome")
    budget = [e for e in trace.get("exclusions") or [] if e.get("stage") == "context budget"]

    retrieved = ui.stage(
        "Retrieved context",
        "The passages retrieval selected for this question (see the Retrieval trace for how).",
        ui.kv(
            [
                ("Passages", f"{len(final):,}"),
                ("Retrieval time", _gen_ms(gen, "retrieval_ms") or "n/a"),
            ]
        ),
        icon_name="layers",
        state="ok" if final else ("skipped" if outcome == "conversational" else "warn"),
        chips=_chip(CAPTURED)
        if outcome != "conversational"
        else ui.chip("Small talk: no search", "ss-neutral"),
        io=f"{len(final)} passages",
        time=_gen_ms(gen, "retrieval_ms"),
    )
    if not final:
        selection_body = '<p class="ss-muted">Nothing to select: no passage was retrieved.</p>'
        selection_state = "skipped"
    else:
        selection_body = ui.kv(
            [
                ("Excerpts given to the model", f"{len(used):,}"),
                ("Left out for the context budget", f"{len(budget):,}"),
                (
                    "Budget",
                    f"{context['max_characters']:,} characters"
                    if context.get("max_characters")
                    else "n/a",
                ),
            ]
        )
        selection_state = "ok"
    selection = ui.stage(
        "Context selection",
        "Fits the passages into the model's context budget, in relevance order.",
        selection_body,
        icon_name="filter",
        state=selection_state,
        chips=_chip(CAPTURED) if final else "",
        io=f"{len(final)} → {len(used)} excerpts" if final else "",
        time=_gen_ms(gen, "context_ms"),
    )
    prompt = ui.stage(
        "Prompt construction",
        "Assembles the instructions, the excerpts and the recent conversation into the model's input.",
        ui.kv(
            [
                (
                    "Earlier turns included",
                    f"{trace.get('history_turns') or 0} (content not stored)",
                ),
                ("Prompt text", "Not stored in traces, by design"),
            ]
        ),
        icon_name="file",
        state="ok" if model_called else "skipped",
        chips=_chip(CAPTURED) if model_called else ui.chip("Model not called", "ss-neutral"),
        time=_gen_ms(gen, "prompt_ms"),
    )
    usage = gen.get("usage") if isinstance(gen.get("usage"), dict) else None
    gen_state = {
        "completed": "ok",
        "failed": "failed",
        "cancelled": "warn",
        "interrupted": "warn",
        "not_started": "skipped",
    }.get(status or "", "")
    gen_chip = {
        "completed": ui.chip("Completed", "ss-ok"),
        "failed": ui.chip("Failed", "ss-bad"),
        "cancelled": ui.chip("Cancelled", "ss-warn"),
        "interrupted": ui.chip("Interrupted", "ss-warn"),
        "not_started": ui.chip("Not called", "ss-neutral"),
        "in_progress": ui.chip("In progress", "ss-info"),
    }.get(status or "", ui.chip(status or "unknown", "ss-neutral"))
    generation_body = ui.kv(
        [
            ("Model", escape(gen.get("model") or "not recorded")),
            ("Waiting for the first words (TTFT)", _gen_ms(gen, "ttft_ms") or "n/a"),
            ("Generation time", _gen_ms(gen, "generation_ms") or "n/a"),
            ("Finish reason", escape(gen.get("finish_reason") or "n/a")),
            ("Input tokens", _tokens(usage, "input_tokens")),
            ("Output tokens", _tokens(usage, "output_tokens")),
            ("Cached input tokens", _tokens(usage, "cached_input_tokens")),
            (
                "Answer length",
                f"{gen.get('answer_chars', 0):,} characters (the text itself is not stored)",
            ),
        ]
    ) + ui.note(
        "Token counts are provider-reported only; nothing is estimated and no cost is calculated."
    )
    if not model_called and status == "not_started":
        generation_body = ui.note(
            "The model was not called: nothing relevant enough was found, so the fixed no-answer "
            "message was sent instead."
            if outcome == "no_answer"
            else "The model was not called for this request."
        )
    generation = ui.stage(
        "Model generation",
        "The answering model writes the reply, streamed to the visitor as it is generated.",
        generation_body,
        icon_name="sparkles",
        state=gen_state,
        chips=gen_chip,
        io=f"{usage.get('output_tokens'):,} tokens out"
        if usage and isinstance(usage.get("output_tokens"), int)
        else "",
        time=_gen_ms(gen, "generation_ms"),
    )
    mapping = trace.get("citations") if isinstance(trace.get("citations"), dict) else None
    if mapping and mapping.get("status") == "recorded":
        summary = mapping.get("summary") or {}
        citation_body = ui.kv(
            [
                ("Sources available to cite", f"{summary.get('available_sources', 0):,}"),
                ("Shown to the visitor", f"{summary.get('shown_to_visitor', 0):,}"),
                ("Linked in the answer", f"{summary.get('cited_sources', 0):,}"),
                (
                    "Citations in the answer",
                    f"{summary.get('citations', 0)} · {summary.get('resolved', 0)} resolved · "
                    f"{summary.get('unresolved', 0)} unresolved · {summary.get('ambiguous', 0)} ambiguous",
                ),
            ]
        ) + ui.note(
            "Shows which available sources the answer links to. It is not a check that a claim is correct."
        )
        unresolved = summary.get("unresolved", 0)
        citation = ui.stage(
            "Citation mapping",
            "Matches the links in the answer to the sources the model was given.",
            citation_body,
            icon_name="link",
            state="warn" if unresolved else "ok",
            chips=_chip(CAPTURED),
            io=f"{summary.get('cited_sources', 0)} of {summary.get('available_sources', 0)} sources linked",
        )
    else:
        reason = (
            "Not applicable: there was no model answer to inspect."
            if mapping is None and (trace.get("trace_version") or 1) >= 3
            else escape(f"Citations: {mapping.get('status')}.")
            if mapping
            else "Citation mapping was not recorded in this trace."
        )
        citation = ui.stage(
            "Citation mapping",
            "Matches the links in the answer to the sources the model was given.",
            f'<p class="ss-muted">{reason}</p>',
            icon_name="link",
            state="skipped",
            chips=_chip(NOT_RECORDED),
        )
    text, css = answer_state(trace, gen)
    final_state = {"ss-ok": "ok", "ss-bad": "failed", "ss-warn": "warn"}.get(css, "")
    outcome_body = ui.kv(
        [
            ("Outcome", ui.chip(text, css)),
            (
                "Delivered to the visitor",
                "yes"
                if gen.get("returned_to_caller")
                else "no: the turn did not deliver a complete answer",
            ),
            ("Time to first answer", _gen_ms(gen, "first_answer_event_ms") or "n/a"),
            ("Whole turn", _gen_ms(gen, "total_ms") or "n/a"),
        ]
    )
    if status == "failed":
        outcome_body += ui.note(
            escape(
                f"Stopped at {gen.get('failure_stage') or 'an unknown stage'} "
                f"({gen.get('error_category') or 'unknown'}). The redacted error is under Failure diagnostics."
            ),
            "bad",
        )
    final_stage = ui.stage(
        "Final outcome",
        "What the visitor received.",
        outcome_body,
        icon_name="flag",
        state=final_state,
        chips=ui.chip(text, css),
        time=_gen_ms(gen, "total_ms"),
    )
    return ui.section_title(
        "Answer journey",
        "from the retrieved context to the reply · every value captured during the turn",
    ) + ui.journey([retrieved, selection, prompt, generation, citation, final_stage])
