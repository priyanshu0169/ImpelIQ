"""
Answer observability: what happened after retrieval for one saved query - generation
lifecycle, timings, provider-reported token usage, citation observability and failure
diagnostics - read from the same saved traces as the Retrieval trace tab (never by
re-running a query).

`answer_html()` is pure (a trace dict in, HTML out) and is what the tests exercise.
Older traces stay readable: version 1 (retrieval only) and version 2 (no usage
measurement or citations) say plainly what was not recorded.
"""

from __future__ import annotations

from html import escape

from shopsage.ui import components as ui
from shopsage.ui.trace_tab import (
    PLAYGROUND_SOURCE,
    RUNS_SOURCE,
    SessionTraces,
    _details,
    _short,
    _table,
    build_selector,
    first_traced_option,
    memory_gone_view,
    open_trace,
    playground_note,
    question_choices,
    run_options,
    selection_html,
    start_view,
    traces_for,
)

NOT_RECORDED_RUN = "Answer observability was not recorded for this run."
NOT_RECORDED_QUERY = (
    "Answer observability was not recorded for this query: the trace was saved before "
    "answer tracing existed."
)
RETRIEVAL_ONLY = (
    "No answer was generated for this query: it comes from a retrieval-only evaluation "
    "run. Its retrieval trace is available."
)
UNAVAILABLE = "Unavailable"

TIMING_ROWS = [
    ("retrieval_ms", "Retrieval", "turn start → retrieval returned"),
    ("context_ms", "Context construction", "excerpts and sources built"),
    ("prompt_ms", "Prompt preparation", "model messages assembled"),
    ("model_request_start_ms", "Model request start", "turn start → answer stream requested"),
    ("ttft_ms", "Model TTFT", "answer stream requested → first generated text"),
    ("generation_ms", "Generation", "answer stream requested → stream ended (or failed)"),
    (
        "first_answer_event_ms",
        "First answer event",
        "turn start → first answer text sent (visitor-perceived)",
    ),
    ("final_event_ms", "Final event", "turn start → last event sent"),
    ("total_ms", "Total turn", "turn start → turn ended"),
]


def _yes_no(value) -> str:
    return "n/a" if value is None else ("yes" if value else "no")


def _status_chip(status: str | None) -> str:
    css = {
        "completed": "ss-ok",
        "not_started": "ss-neutral",
        "failed": "ss-bad",
        "cancelled": "ss-warn",
        "interrupted": "ss-warn",
        "in_progress": "ss-info",
    }.get(status or "", "ss-neutral")
    return ui.chip(status or "unknown", css)


def _summary(trace: dict, gen: dict) -> str:
    empty = gen.get("empty_output")
    return ui.facts(
        [
            ui.fact("Query", escape(trace.get("question", "")[:120])),
            ui.fact(
                "Generation status",
                _status_chip(gen.get("status")),
                escape(gen.get("result") or ""),
            ),
            ui.fact(
                "Model called", _yes_no(gen.get("model_called")), escape(gen.get("model") or "")
            ),
            ui.fact(
                "Answer returned",
                _yes_no(gen.get("returned_to_caller")),
                "every event reached the caller"
                if gen.get("returned_to_caller")
                else "the turn did not deliver a complete answer",
            ),
            ui.fact(
                "Empty output", _yes_no(empty), "the no-answer message replaced it" if empty else ""
            ),
            ui.fact(
                "Partial output",
                _yes_no(gen.get("partial_answer")),
                "text sent before the turn ended abnormally",
            ),
            ui.fact("Finish reason", escape(gen.get("finish_reason") or "n/a")),
            ui.fact("Error category", escape(gen.get("error_category") or "none")),
        ]
    ) + ui.note(
        "Answer text is not stored in traces (only its length: "
        f"{gen.get('answer_chars', 0)} characters in {gen.get('content_chunks', 0)} chunk(s))."
    )


def _timings(trace: dict, gen: dict) -> str:
    timings = gen.get("timings_ms") or {}
    rows = [
        [escape(name), f"{timings[key]:,} ms" if key in timings else "n/a", escape(definition)]
        for key, name, definition in TIMING_ROWS
    ]
    channel = trace.get("channel_ms")
    note = ui.note(
        "<b>Model TTFT</b> is the answering model's own latency (stream requested → first "
        "text). <b>First answer event</b> is what a visitor waits for: it includes retrieval, "
        "context and prompt preparation, and for a no-answer turn it is the canned message "
        "(the model is not called). All times use a monotonic clock."
        + (
            f" The dense/BM25 channel reconstruction ran after the turn ({channel} ms) and is "
            "not part of any number here."
            if channel is not None
            else ""
        )
    )
    return note + _table(["Measure", "Value", "Definition"], rows, {1})


def _usage(gen: dict) -> str:
    usage = gen.get("usage")
    if not isinstance(usage, dict) or "measurement" not in usage:
        return ui.note(
            "Token usage was not recorded in this trace (saved before usage tracking).", "warn"
        )

    def value(key: str) -> str:
        number = usage.get(key)
        return UNAVAILABLE if number is None else f"{number:,}"

    rows = [
        ["Input tokens", value("input_tokens")],
        ["Output tokens", value("output_tokens")],
        ["Total tokens", value("total_tokens")],
        ["Cached input tokens", value("cached_input_tokens")],
        ["Measurement", escape(usage["measurement"])],
        ["Source", escape(usage.get("source", ""))],
    ]
    return ui.note(
        "Only provider-reported numbers are shown. Nothing is estimated, missing usage is "
        "not zero, and no cost is calculated."
    ) + _table(["Token usage", "Value"], rows, {1})


def _citation_status_chip(status: str) -> str:
    css = {"resolved": "ss-ok", "cited": "ss-ok", "unresolved": "ss-bad", "ambiguous": "ss-warn"}
    return ui.chip(status, css.get(status, "ss-neutral"))


def retrieved_not_selected(trace: dict) -> list[dict]:
    """
    Pages among the retrieval candidates (fusion) with no chunk in the final context, from
    data already in the trace. Page = URL, or the document when a chunk has no URL.
    """
    from shopsage.rag.trace import status_of

    candidates = trace.get("candidates") or {}
    context = trace.get("context") or {}
    used = set(context.get("used") or [item["point_id"] for item in trace.get("final") or []])

    def page_of(point_id: str) -> str:
        meta = candidates.get(point_id) or {}
        return meta.get("url") or f"doc:{meta.get('document_id', point_id)}"

    selected_pages = {page_of(point_id) for point_id in used}
    pages: dict[str, dict] = {}
    for item in trace.get("fusion") or []:
        point_id = item["point_id"]
        page = page_of(point_id)
        if page in selected_pages:
            continue
        meta = candidates.get(point_id) or {}
        entry = pages.setdefault(
            page,
            {
                "title": meta.get("title"),
                "url": meta.get("url"),
                "document_id": meta.get("document_id"),
                "best_fused_rank": item["rrf_rank"],
                "chunks": 0,
                "why": status_of(trace, point_id),
            },
        )
        entry["chunks"] += 1
    return sorted(pages.values(), key=lambda page: page["best_fused_rank"])


def _citations(trace: dict) -> str:
    label = ui.note(
        "<b>Citation observability</b> shows which of the sources available to the model the "
        "answer references. It does not judge whether a citation, or the answer, is correct."
    )
    mapping = trace.get("citations")
    gen = trace.get("generation") or {}
    if mapping is None and (trace.get("trace_version") or 1) >= 3:
        # Version 3 records citations for every model answer; none means there was none.
        reason = (
            "the model was not called"
            if not gen.get("model_called")
            else f"the turn ended as '{gen.get('status')}' before an answer was complete"
        )
        return label + ui.note(escape(f"Not applicable: no model answer to inspect ({reason})."))
    if mapping is None:
        return label + ui.note("Citation observability was not recorded in this trace.", "warn")
    if mapping.get("status") != "recorded":
        return label + ui.note(escape(f"Citations: {mapping.get('status')}."), "warn")
    summary = mapping.get("summary") or {}
    facts = ui.facts(
        [
            ui.fact(
                "Retrieved candidates",
                str(len(trace.get("fusion") or [])),
                f"{len(retrieved_not_selected(trace))} page(s) retrieved but not selected",
            ),
            ui.fact(
                "Final context chunks",
                str(summary.get("final_context_chunks", 0)),
                "passed to the model",
            ),
            ui.fact(
                "Available sources",
                str(summary.get("available_sources", 0)),
                f"{summary.get('shown_to_visitor', 0)} shown to the visitor",
            ),
            ui.fact(
                "Actually cited",
                str(summary.get("cited_sources", 0)),
                f"{summary.get('available_but_uncited', 0)} available but uncited",
            ),
            ui.fact(
                "Citations in answer",
                str(summary.get("citations", 0)),
                f"{summary.get('resolved', 0)} resolved · {summary.get('unresolved', 0)} unresolved · {summary.get('ambiguous', 0)} ambiguous",
            ),
            ui.fact(
                "Shown vs cited",
                f"{summary.get('shown_but_not_cited', 0)} / {summary.get('cited_but_not_shown', 0)}",
                "shown but not cited / cited but not shown",
            ),
        ]
    )
    sources = mapping.get("available_sources") or []

    def source_rows(items):
        return [
            [
                ", ".join(str(n) for n in s.get("excerpt_numbers") or []),
                f"<b>{escape(s.get('title') or '(untitled)')}</b>"
                + (f"<span class='ss-small'>{escape(s['url'])}</span>" if s.get("url") else ""),
                ", ".join(_short(d) for d in s.get("document_ids") or []),
                ", ".join(_short(c) for c in s.get("chunk_ids") or []),
                _yes_no(s.get("shown_to_visitor")),
                _citation_status_chip(s.get("status", "")),
            ]
            for s in items
        ]

    citations = mapping.get("citations") or []

    def citation_rows(items):
        return [
            [
                escape(c.get("marker", "")),
                escape(c.get("kind", "")),
                f"<span class='ss-small'>{escape(c.get('url') or '')}</span>",
                _citation_status_chip(c.get("status", "")),
                escape(c.get("title") or ""),
                ", ".join(_short(d) for d in c.get("document_ids") or []),
                ", ".join(_short(x) for x in c.get("chunk_ids") or []),
                escape(c.get("mapping") or "n/a"),
                _yes_no(c.get("in_final_context")),
                escape(c.get("note") or ""),
            ]
            for c in items
        ]

    citation_head = [
        "Marker",
        "Kind",
        "URL",
        "Status",
        "Resolved source",
        "Document",
        "Chunks",
        "Mapping",
        "In context",
        "Note",
    ]
    source_head = [
        "Excerpt #",
        "Source",
        "Document",
        "Chunks in context",
        "Shown to visitor",
        "Status",
    ]
    uncited = [s for s in sources if s.get("status") != "cited"]
    unresolved = [c for c in citations if c.get("status") == "unresolved"]
    ambiguous = [c for c in citations if c.get("status") == "ambiguous"]
    resolved = [c for c in citations if c.get("status") == "resolved"]
    not_selected = retrieved_not_selected(trace)
    not_selected_rows = [
        [
            str(page["best_fused_rank"]),
            f"<b>{escape(page['title'] or '(untitled)')}</b>"
            + (f"<span class='ss-small'>{escape(page['url'])}</span>" if page["url"] else ""),
            _short(page["document_id"]) if page["document_id"] else "",
            str(page["chunks"]),
            escape(page["why"]),
        ]
        for page in not_selected
    ]
    return (
        label
        + facts
        + _details(
            "Retrieved but not selected (pages never given to the model)",
            ui.note(
                "Pages among the retrieval candidates that had no excerpt in the final "
                "context. The stage is the one recorded by the retrieval trace."
            )
            + _table(
                ["Best fused rank", "Page", "Document", "Candidate chunks", "Where it stopped"],
                not_selected_rows,
                {0, 3},
            ),
            count=str(len(not_selected)),
        )
        + _details(
            "Available sources (what the model could cite)",
            _table(source_head, source_rows(sources)),
            open_=True,
            count=str(len(sources)),
        )
        + _details(
            "Citations found in the answer",
            _table(citation_head, citation_rows(citations)),
            open_=True,
            count=str(len(citations)),
        )
        + _details(
            "Resolved citations",
            _table(citation_head, citation_rows(resolved)),
            count=str(len(resolved)),
        )
        + _details(
            "Available but uncited sources",
            _table(source_head, source_rows(uncited)),
            count=str(len(uncited)),
        )
        + _details(
            "Unresolved citations",
            _table(citation_head, citation_rows(unresolved)),
            count=str(len(unresolved)),
        )
        + _details(
            "Ambiguous citations",
            _table(citation_head, citation_rows(ambiguous)),
            count=str(len(ambiguous)),
        )
        + (
            ui.note("More than 50 citations: only the first 50 were recorded.", "warn")
            if mapping.get("truncated")
            else ""
        )
    )


def _diagnostics(gen: dict) -> str:
    status = gen.get("status")
    ending = {
        "completed": "completed",
        "not_started": "not started (no model call)",
        "failed": "failed",
        "cancelled": "cancelled",
        "interrupted": "interrupted",
        "in_progress": "still in progress when saved",
    }.get(status or "", status or "unknown")
    rows = [
        ["Stream ended", _status_chip(status) + " " + escape(ending)],
        ["Failure stage", escape(gen.get("failure_stage") or "none")],
        ["Error category", escape(gen.get("error_category") or "none")],
        ["Error", escape(gen.get("error") or "none")],
        ["Model called", _yes_no(gen.get("model_called"))],
        ["Partial output produced", _yes_no(gen.get("partial_answer"))],
        ["Caller received the response", _yes_no(gen.get("returned_to_caller"))],
    ]
    return _table(["Diagnostic", "Value"], rows)


def answer_html(trace: dict) -> str:
    """The answer-generation record of one saved trace (pure; escapes what it shows)."""
    if not isinstance(trace, dict) or "question" not in trace:
        return ui.wrap(ui.note("This trace is unreadable.", "bad"))
    gen = trace.get("generation")
    head = (
        '<div class="ss-header">'
        f"<h2>{escape(trace['question'][:140])}</h2>"
        f'<span class="ss-sub">{escape(trace.get("source", ""))} · {escape(trace.get("created_at", ""))}'
        f" · trace <code>{escape(trace.get('trace_id', 'n/a'))}</code> · version {trace.get('trace_version', 1)}</span></div>"
    )
    if gen is None:
        message = NOT_RECORDED_QUERY if (trace.get("trace_version") or 1) < 2 else RETRIEVAL_ONLY
        return ui.wrap(head + ui.note(message, "warn"))
    sections = [
        _details("A. Answer summary", _summary(trace, gen)),
        _details("B. Timing breakdown", _timings(trace, gen)),
        _details("C. Token usage", _usage(gen)),
        _details("D. Citation observability", _citations(trace)),
        _details("E. Failure diagnostics", _diagnostics(gen)),
        _details(
            "F. Retrieval trace",
            ui.note(
                "The retrieval side of this same query (same run, same question, trace "
                f"<code>{escape(trace.get('trace_id', 'n/a'))}</code>) is in the Retrieval "
                "trace tab. Use “Open in Retrieval trace” above."
            ),
        ),
    ]
    technical = ui.section_title(
        "Technical details", "lifecycle, timings, token usage, citation mapping, diagnostics"
    )
    from shopsage.ui.journey import answer_journey

    return ui.wrap(
        head
        + answer_overview(trace, gen)
        + answer_journey(trace, gen)
        + f'<div class="ss-technical">{technical}{"".join(sections)}</div>'
    )


def answer_state(trace: dict, gen: dict) -> tuple[str, str]:
    """What happened to the answer, in plain words, and a chip colour."""
    status = gen.get("status")
    if status == "completed":
        return ("Answered", "ss-ok")
    if status == "failed":
        stage = gen.get("failure_stage") or "an unknown stage"
        return (f"Failed during {stage} - no complete answer", "ss-bad")
    if status in ("cancelled", "interrupted"):
        return (f"{status.capitalize()} before the answer was complete", "ss-warn")
    if status == "in_progress":
        return ("Still in progress when the trace was saved", "ss-info")
    if trace.get("outcome") == "no_answer":
        return ("Not answered: nothing relevant enough was found (model not called)", "ss-warn")
    if trace.get("outcome") == "conversational":
        return ("Small-talk reply: the knowledge base was not used", "ss-neutral")
    return ("No model answer", "ss-neutral")


def source_ladder(trace: dict) -> list[tuple[str, str, str]]:
    """
    (label, value, meaning) from retrieval to the answer text, each step from recorded data
    only: retrieved pages -> excerpts given to the model -> sources shown -> linked in text.
    """
    from shopsage.ui.trace_tab import selected_pages

    context = trace.get("context") or {}
    mapping = trace.get("citations") if isinstance(trace.get("citations"), dict) else None
    summary = (mapping or {}).get("summary") or {}
    recorded = bool(mapping) and mapping.get("status") == "recorded"
    retrieved = len(selected_pages(trace)) + len(retrieved_not_selected(trace))
    return [
        ("Pages retrieved", f"{retrieved:,}", "found by search, before ranking"),
        (
            "Given to the model",
            f"{len(context.get('used') or []):,} excerpts" if context else "n/a",
            "the context the answer could draw on",
        ),
        (
            "Shown to the visitor",
            f"{len(context.get('sources') or []):,}" if context else "n/a",
            "citation cards under the answer",
        ),
        (
            "Linked in the answer",
            f"{summary.get('cited_sources', 0):,}" if recorded else "not recorded",
            "sources the answer text links to",
        ),
    ]


def answer_overview(trace: dict, gen: dict) -> str:
    """The readable first view: outcome, waiting time, and the path from sources to answer."""
    text, css = answer_state(trace, gen)
    timings = gen.get("timings_ms") or {}

    def ms(key: str) -> str:
        value = timings.get(key)
        return f"{value:,} ms" if isinstance(value, int) else "n/a"

    facts = ui.facts(
        [
            ui.fact("Time to first answer", ms("first_answer_event_ms"), "what the visitor waited"),
            ui.fact("Total time", ms("total_ms"), "the whole turn"),
        ]
        + [ui.fact(label, escape(value), meaning) for label, value, meaning in source_ladder(trace)]
    )
    failure = (
        ui.note(
            escape(
                f"Failure stage: {gen.get('failure_stage') or 'unknown'} · category "
                f"{gen.get('error_category') or 'unknown'}. The redacted error is under "
                "Failure diagnostics."
            ),
            "bad",
        )
        if gen.get("status") == "failed"
        else ""
    )
    return (
        '<div class="ss-panel">'
        + ui.section_title("Request summary")
        + f"<p style='margin:4px 0 8px'>{ui.chip(text, css)}</p>"
        + facts
        + failure
        + ui.note(
            "“Linked in the answer” counts the sources the answer text links to. It is not a "
            "check that the answer, or any claim in it, is correct."
        )
        + "</div>"
    )


def not_recorded_view(text: str) -> str:
    return ui.empty_state("No answer trace to show", escape(text), "clock", "warn")


def run_view(option: str | None) -> tuple[list, str, str]:
    """(question choices, message html, view html) for a run or trace file. Never re-runs."""
    traces, text = traces_for(option)
    if not traces:
        if not option:
            return [], selection_html(RUNS_SOURCE, None, None), start_view("Choose a run")
        return [], selection_html(RUNS_SOURCE, option, None), not_recorded_view(NOT_RECORDED_RUN)
    return (
        question_choices(traces),
        selection_html(RUNS_SOURCE, option, traces[0]["question"], message=text),
        answer_html(traces[0]),
    )


def build_answer_tab(session: SessionTraces, tabs, trace_controls: dict):
    """Build the Answer observability tab inside the caller's gr.Tab; returns (loader, outputs)."""
    import gradio as gr

    from shopsage.ui.trace_tab import TRACE_TAB_ID

    source, run, question, refresh, message, view = build_selector("answers", render_view=False)
    with gr.Row(elem_classes="ss-tight"):
        open_retrieval = gr.Button(
            "Open this question in Retrieval trace",
            size="sm",
            scale=0,
            min_width=260,
            variant="secondary",
            elem_id="ss-open-retrieval",
        )
    view.render()  # under the shortcut, so the button stays next to the selection

    def show_run(option):
        choices, note, html = run_view(option)
        return gr.update(choices=choices, value=0 if choices else None), note, html

    def load():
        options = run_options()
        with_trace = first_traced_option(options)
        return gr.update(choices=options, value=with_trace), *show_run(with_trace)

    def pick_source(kind):
        if kind == PLAYGROUND_SOURCE:
            choices = session.choices()
            items = list(session.items)
            note = playground_note(len(items))
            first = items[0]["question"] if items else None
            return (
                gr.update(choices=[], value=None, interactive=False),
                gr.update(choices=choices, value=choices[0][1] if choices else None),
                selection_html(PLAYGROUND_SOURCE, None, first, len(items), note),
                answer_html(items[0])
                if items
                else ui.empty_state("No playground turn yet", escape(note), "message"),
            )
        return (
            gr.update(choices=run_options(), value=None, interactive=True),
            gr.update(choices=[], value=None),
            selection_html(RUNS_SOURCE, None, None),
            start_view("Choose a run"),
        )

    def pick_question(kind, option, index):
        if kind == PLAYGROUND_SOURCE:
            items = list(session.items)
            ok = index is not None and 0 <= index < len(items)
            return (
                selection_html(kind, None, items[index]["question"] if ok else None, len(items)),
                answer_html(items[index])
                if ok
                else (memory_gone_view() if index is not None else start_view("Choose a question")),
            )
        traces, text = traces_for(option)
        ok = index is not None and 0 <= index < len(traces)
        if ok:
            view_html = answer_html(traces[index])
        elif not traces:
            view_html = not_recorded_view(NOT_RECORDED_RUN if option else text)
        else:
            view_html = start_view("Choose a question")
        return (
            selection_html(kind, option, traces[index]["question"] if ok else None, message=text),
            view_html,
        )

    def to_retrieval(kind, option, index):
        return (gr.Tabs(selected=TRACE_TAB_ID), *open_trace(kind, option, index, session))

    source.input(pick_source, source, [run, question, message, view])
    refresh.click(pick_source, source, [run, question, message, view])
    run.input(show_run, run, [question, message, view])
    question.input(pick_question, [source, run, question], [message, view])
    open_retrieval.click(
        to_retrieval,
        [source, run, question],
        [
            tabs,
            trace_controls["source"],
            trace_controls["run"],
            trace_controls["question"],
            trace_controls["message"],
            trace_controls["view"],
        ],
    )
    return load, [run, question, message, view]
