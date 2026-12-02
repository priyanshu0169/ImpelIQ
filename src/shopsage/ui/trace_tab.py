"""
Retrieval trace: inspect how one query travelled through the pipeline, from a saved
trace - never by re-running retrieval.

Sources:
* evaluation runs whose traces were saved (see evaluation/trace_store.py); a run saved
  before tracing existed says so plainly and is not re-run;
* the playground turns of this server session (kept in memory only, last 20).

`trace_html()` is pure (a trace dict in, HTML out) and is what the tests exercise.
"""

from __future__ import annotations

from collections import deque
from html import escape

from shopsage.evaluation import run_catalog as catalog
from shopsage.evaluation import trace_store
from shopsage.rag.trace import best_ranks, channel_of, status_of
from shopsage.ui import components as ui

PLAYGROUND_SOURCE = "Playground (this session)"
RUNS_SOURCE = "Evaluation runs"
NOT_RECORDED = (
    "No retrieval trace was recorded for this run. Traces are saved only for runs made "
    "after tracing was added; older runs are not re-run to reconstruct one."
)


class SessionTraces:
    """The playground's recent traces, in memory only (never written to disk)."""

    def __init__(self, size: int = 20) -> None:
        self.items: deque[dict] = deque(maxlen=size)

    def add(self, trace) -> None:
        self.items.appendleft(trace.to_dict() if hasattr(trace, "to_dict") else trace)

    def choices(self) -> list[tuple[str, int]]:
        return [
            (f"{item.get('created_at', '')[11:19]} · {item.get('question', '')[:80]}", index)
            for index, item in enumerate(self.items)
        ]


# --- Rendering -------------------------------------------------------------------------------


def _short(point_id: str) -> str:
    return f'<code title="{escape(point_id)}">{escape(point_id[:8])}</code>'


def _source(trace: dict, point_id: str) -> str:
    meta = (trace.get("candidates") or {}).get(point_id) or {}
    title = meta.get("title") or "(untitled)"
    url = meta.get("url")
    where = f'<span class="ss-small">{escape(url)}</span>' if url else ""
    return f"<b>{escape(title)}</b>{where}"


def _status_chip(trace: dict, point_id: str) -> str:
    status = status_of(trace, point_id)
    css = (
        "ss-ok"
        if status == "selected"
        else "ss-warn"
        if status.startswith("selected")
        else "ss-neutral"
    )
    return ui.chip(status, css)


def _table(head: list[str], rows: list[list[str]], numeric: set[int] = frozenset()) -> str:
    if not rows:
        return '<p class="ss-muted">Nothing recorded at this stage.</p>'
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
    return (
        '<div class="ss-table-wrap" style="max-height:460px;overflow:auto">'
        f'<table class="ss-table"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def _details(title: str, body: str, open_: bool = False, count: str = "") -> str:
    badge = f' <span class="ss-muted">· {escape(count)}</span>' if count else ""
    return (
        f'<details {"open" if open_ else ""} style="margin:10px 0">'
        f'<summary style="cursor:pointer;font-weight:650;font-size:15px">{escape(title)}{badge}</summary>'
        f'<div style="margin-top:8px">{body}</div></details>'
    )


def _num(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else escape(str(value))


def _channel_section(trace: dict, channel: str) -> str:
    searches = trace.get("searches") or []
    if not searches:
        return '<p class="ss-muted">No search was run for this query.</p>'
    parts = []
    for search in searches:
        hits = search.get(channel)
        label = f"Search {search['number']}: “{search['query']}”" + (
            f" · types {', '.join(search['content_types'])}" if search.get("content_types") else ""
        )
        if hits is None:
            parts.append(
                _details(
                    label,
                    ui.note(
                        f"{channel.title()} candidates: {escape(search.get('channels', 'not recorded'))}."
                    ),
                )
            )
            continue
        rows = [
            [str(rank), _source(trace, pid), _short(pid), _num(score), _status_chip(trace, pid)]
            for pid, rank, score in hits
        ]
        floor = f" · dense floor {search.get('min_score')}" if channel == "dense" else ""
        parts.append(
            _details(
                label,
                _table(["Rank", "Source", "Point", "Score", "Final status"], rows, {0, 3}),
                count=f"{len(hits)} of limit {search.get('limit')}{floor}",
            )
        )
    note = ui.note(
        "Each channel was re-run separately after the turn with the query's own vectors, "
        "filter, limit and threshold (read-only, no new embeddings). Scores: dense = cosine "
        "similarity; sparse = BM25 with Qdrant IDF."
    )
    return note + "".join(parts)


def _fusion_section(trace: dict) -> str:
    rows = []
    for item in trace.get("fusion") or []:
        pid = item["point_id"]
        dense, sparse = best_ranks(trace, pid)
        rows.append(
            [
                str(item["rrf_rank"]),
                _source(trace, pid),
                _short(pid),
                _num(item["rrf_score"], 5),
                _num(dense, 0),
                _num(sparse, 0),
                escape(channel_of(trace, pid)),
                str(len(item.get("matched_queries") or [])),
                _status_chip(trace, pid),
            ]
        )
    per_search = "".join(
        _details(
            f"Search {s['number']} fused by Qdrant (RRF of dense + sparse)",
            _table(
                ["Rank", "Source", "Point", "Qdrant RRF score"],
                [
                    [str(r), _source(trace, p), _short(p), _num(sc)]
                    for p, r, sc in s.get("fused") or []
                ],
                {0, 3},
            ),
            count=f"{len(s.get('fused') or [])} hits",
        )
        for s in trace.get("searches") or []
    )
    intro = ui.note(
        "Two fusion steps: Qdrant fuses each search's dense and sparse legs (RRF), then the "
        "pipeline fuses all searches with RRF (k = 60). Best dense / sparse rank = the best "
        "rank across searches in each re-run channel."
    )
    table = _table(
        [
            "RRF rank",
            "Source",
            "Point",
            "RRF score",
            "Best dense",
            "Best sparse",
            "Channel",
            "Queries",
            "Final status",
        ],
        rows,
        {0, 3, 4, 5, 7},
    )
    return intro + table + per_search


def _rerank_section(trace: dict) -> str:
    rerank = trace.get("rerank") or {}
    head = ui.facts(
        [
            ui.fact("Status", escape(rerank.get("status", "n/a"))),
            ui.fact(
                "Sent to reranker",
                str(len(rerank.get("sent") or [])),
                f"limit {rerank.get('limit', 'n/a')}",
            ),
            ui.fact("Relevance floor", _num(rerank.get("floor"), 1), "minRerankScore (0-10)"),
        ]
    )
    sent = {item["point_id"]: item for item in rerank.get("sent") or []}
    order = rerank.get("order") or []
    rows = []
    for item in order:
        pid = item["point_id"]
        before = sent.get(pid, {})
        rows.append(
            [
                str(item["rerank_rank"]),
                _source(trace, pid),
                _short(pid),
                _num(before.get("fused_rank"), 0),
                _num(before.get("fused_score"), 5),
                _num(item.get("rerank_score"), 1),
                _status_chip(trace, pid),
            ]
        )
    if not order and sent:
        rows = [
            [
                str(i),
                _source(trace, pid),
                _short(pid),
                _num(item.get("fused_rank"), 0),
                _num(item.get("fused_score"), 5),
                "n/a",
                _status_chip(trace, pid),
            ]
            for i, (pid, item) in enumerate(sent.items(), 1)
        ]
    return head + _table(
        [
            "Rerank rank",
            "Source",
            "Point",
            "Fused rank",
            "Fused score",
            "Rerank score",
            "Final status",
        ],
        rows,
        {0, 3, 4, 5},
    )


def _final_section(trace: dict) -> str:
    context = trace.get("context") or {}
    used = context.get("used")
    rows = [
        [
            str(item["order"]),
            _source(trace, item["point_id"]),
            _short(item["point_id"]),
            _num(item.get("rerank_score"), 1),
            _num(item.get("retrieval_score"), 5),
            "n/a" if used is None else ("yes" if item["point_id"] in used else "no"),
        ]
        for item in trace.get("final") or []
    ]
    sources = context.get("sources")
    cited = (
        "<ol>"
        + "".join(
            f"<li>{escape(s.get('title') or '')} <span class='ss-small'>{escape(s.get('url') or '')}</span></li>"
            for s in sources
        )
        + "</ol>"
        if sources
        else '<p class="ss-muted">No citations recorded (retrieval-only run, no answer, or small talk).</p>'
    )
    budget = (
        f"Context budget: maxContextCharacters={context['max_characters']}."
        if context.get("max_characters")
        else ""
    )
    return (
        _table(
            ["Order", "Source", "Point", "Rerank score", "Fused score", "In model context"],
            rows,
            {0, 3, 4},
        )
        + ui.section_title("Sources cited to the visitor", budget)
        + cited
    )


def _exclusion_section(trace: dict) -> str:
    rows = [
        [
            _source(trace, e["point_id"]),
            _short(e["point_id"]),
            escape(e["stage"]),
            escape(e["reason"]),
        ]
        for e in trace.get("exclusions") or []
    ]
    not_cited = (trace.get("context") or {}).get("not_cited") or []
    rows += [
        [_source(trace, n["point_id"]), _short(n["point_id"]), "citations", escape(n["reason"])]
        for n in not_cited
    ]
    note = ui.note(
        "Reasons are shown only where the pipeline applies an explicit rule. Otherwise the "
        "stage is named and the reason is marked as not exposed - it is never guessed."
    )
    stages = "".join(
        f"<li><b>{escape(s['stage'])}</b> ({escape(s.get('note') or '')}): "
        f"{s['count_before']} → {s['count_after']} chunks"
        + (
            f"; {len(s['substituted'])} excerpt(s) replaced by another chunk of the same document"
            if s.get("substituted")
            else ""
        )
        + ("; reordered" if s.get("reordered") else "")
        + (f"; added {len(s['added'])}" if s.get("added") else "")
        + "</li>"
        for s in trace.get("stages") or []
    )
    stage_html = ui.section_title("Other stages") + (
        f"<ul>{stages}</ul>"
        if stages
        else '<p class="ss-muted">No reordering or substitution stage ran.</p>'
    )
    return note + _table(["Source", "Point", "Stage", "Reason"], rows) + stage_html


def _plan_section(trace: dict) -> str:
    plan = trace.get("planning") or {}
    rewritten = plan.get("rewritten")
    rows = [
        ["Original query", escape(trace.get("question", ""))],
        ["Planner status", escape(plan.get("status", "not recorded"))],
        [
            "Standalone (rewritten) query",
            escape(plan.get("standalone_question", "n/a"))
            + (
                ""
                if rewritten is None
                else f" {ui.chip('rewritten' if rewritten else 'unchanged', 'ss-info' if rewritten else 'ss-neutral')}"
            ),
        ],
        [
            "Search queries",
            "<br>".join(escape(q) for q in plan.get("search_queries") or []) or "n/a",
        ],
        ["Content-type hints", escape(", ".join(plan.get("content_types") or []) or "none")],
        [
            "Planner suggestions (before settings)",
            "<br>".join(escape(q) for q in plan.get("planner_queries") or []) or "n/a",
        ],
        [
            "Earlier conversation turns",
            str(trace.get("history_turns", 0)) + " (content not stored)",
        ],
    ]
    if trace.get("recency"):
        r = trace["recency"]
        rows.append(
            [
                "Recency",
                escape(
                    f"{r.get('mode')} · sections {', '.join(r.get('sections') or [])} · {len(r.get('dated_candidates') or [])} dated candidates added"
                ),
            ]
        )
    if trace.get("offerings"):
        rows.append(
            ["Offerings named", escape(", ".join(trace["offerings"].get("named") or []) or "none")]
        )
    return _table(["Item", "Value"], rows)


OUTCOME_TEXT = {
    "grounded": ("Answered from the knowledge base", "ss-ok"),
    "no_answer": (
        "Not answered: nothing relevant enough was found, so the no-answer message was sent",
        "ss-warn",
    ),
    "conversational": ("Small talk: the knowledge base was not searched", "ss-neutral"),
}


def safe_link(title: str, url: str | None) -> str:
    """A title linked to its page; only http(s) addresses become links (escaped)."""
    text = f"<b>{escape(title or '(untitled)')}</b>"
    if url and url.lower().startswith(("http://", "https://")):
        return (
            f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{text}</a>'
            f'<span class="ss-small">{escape(url)}</span>'
        )
    return text + (f'<span class="ss-small">{escape(url)}</span>' if url else "")


def outcome_text(trace: dict) -> tuple[str, str]:
    """What happened to the request, in plain words, and a chip colour."""
    if trace.get("status") == "failed" or trace.get("error"):
        return ("Failed before it finished", "ss-bad")
    outcome = trace.get("outcome")
    if outcome in OUTCOME_TEXT:
        return OUTCOME_TEXT[outcome]
    return ("Retrieval only: no answer was generated for this query", "ss-neutral")


def selected_pages(trace: dict) -> list[tuple[str, str | None]]:
    """The pages of the final selected chunks, in order, one entry per page."""
    candidates = trace.get("candidates") or {}
    pages, seen = [], set()
    for item in trace.get("final") or []:
        meta = candidates.get(item.get("point_id")) or {}
        key = meta.get("url") or meta.get("document_id") or item.get("point_id")
        if key in seen:
            continue
        seen.add(key)
        pages.append((meta.get("title") or "(untitled)", meta.get("url")))
    return pages


def request_summary(trace: dict) -> str:
    """
    The readable first view of a trace: what was asked, what happened, how much was found,
    kept and given to the model, which pages were used, and how long it took.
    """
    text, css = outcome_text(trace)
    context = trace.get("context") or {}
    found = len(trace.get("fusion") or [])
    kept = len(trace.get("final") or [])
    given = len(context.get("used") or []) if context else None
    retrieval_ms = sum(v for v in (trace.get("timings_ms") or {}).values() if isinstance(v, int))
    total_ms = ((trace.get("generation") or {}).get("timings_ms") or {}).get("total_ms")
    flow = ui.facts(
        [
            ui.fact("Candidates found", f"{found:,}", "passages retrieved by all searches"),
            ui.fact("Kept after ranking", f"{kept:,}", "passed the relevance floors"),
            ui.fact(
                "Given to the model",
                "n/a" if given is None else f"{given:,}",
                "excerpts in the answer's context" if given is not None else "no answer step",
            ),
            ui.fact(
                "Time",
                f"{retrieval_ms:,} ms" if retrieval_ms else "n/a",
                "retrieval"
                + (f" · whole turn {total_ms:,} ms" if isinstance(total_ms, int) else ""),
            ),
        ]
    )
    shown = context.get("sources") or []
    pages = selected_pages(trace)
    if shown:
        listing = (
            ui.section_title("Sources shown to the visitor", "the citation cards under the answer")
            + "<ol>"
            + "".join(f"<li>{safe_link(s.get('title') or '', s.get('url'))}</li>" for s in shown)
            + "</ol>"
        )
    elif pages:
        listing = (
            ui.section_title("Pages selected for the answer", "the pages of the final chunks")
            + "<ol>"
            + "".join(f"<li>{safe_link(t, u)}</li>" for t, u in pages)
            + "</ol>"
        )
    else:
        listing = '<p class="ss-muted">No page was selected for this query.</p>'
    return (
        '<div class="ss-panel">'
        + ui.section_title("Request summary")
        + f"<p style='margin:4px 0 8px'>{ui.chip(text, css)}</p>"
        + flow
        + listing
        + "</div>"
    )


def trace_html(trace: dict) -> str:
    """
    A readable summary first, then every pipeline stage as a collapsed section under
    "Technical details" (pure; escapes everything it shows).
    """
    if not isinstance(trace, dict) or "question" not in trace:
        return ui.wrap(ui.note("This trace is unreadable.", "bad"))
    status = trace.get("status", "unknown")
    status_css = {"complete": "ss-ok", "failed": "ss-bad"}.get(status, "ss-warn")
    head = (
        '<div class="ss-header">'
        f"<h2>{escape(trace['question'][:140])}</h2>"
        f"{ui.chip(status, status_css)} "
        f'<span class="ss-sub">{escape(trace.get("source", ""))} · {escape(trace.get("created_at", ""))}'
        f" · outcome {escape(str(trace.get('outcome') or 'n/a'))}</span></div>"
    )
    error = (
        ui.note(
            "Failed: "
            + escape(trace["error"])
            + " - the sections show what was recorded before the failure.",
            "bad",
        )
        if trace.get("error")
        else ""
    )
    searches = trace.get("searches") or []
    rerank = trace.get("rerank") or {}
    context = trace.get("context") or {}
    facts = ui.facts(
        [
            ui.fact(
                "Query rewritten", "yes" if (trace.get("planning") or {}).get("rewritten") else "no"
            ),
            ui.fact(
                "Searches",
                str(len(searches)),
                f"{len((trace.get('planning') or {}).get('search_queries') or [])} queries",
            ),
            ui.fact("Fused candidates", str(len(trace.get("fusion") or []))),
            ui.fact(
                "Sent to reranker",
                str(len(rerank.get("sent") or [])),
                escape(rerank.get("status", "")),
            ),
            ui.fact(
                "Selected",
                str(len(trace.get("final") or [])),
                f"{len(context.get('used') or [])} in model context" if context else "",
            ),
            ui.fact("Cited sources", str(len(context.get("sources") or [])) if context else "n/a"),
        ]
    )
    timings = trace.get("timings_ms") or {}
    timing_text = " · ".join(f"{k} {v} ms" for k, v in timings.items()) or "n/a"
    if trace.get("channel_ms") is not None:
        timing_text += (
            f" · (channel re-run afterwards: {trace['channel_ms']} ms, not part of the request)"
        )
    sections = [
        _details("Stage counts", facts),
        _details("1. Query and rewriting", _plan_section(trace)),
        _details(
            "2. Dense candidates",
            _channel_section(trace, "dense"),
            count=f"{len(searches)} searches",
        ),
        _details(
            "3. Sparse (BM25) candidates",
            _channel_section(trace, "sparse"),
            count=f"{len(searches)} searches",
        ),
        _details(
            "4. Fusion",
            _fusion_section(trace),
            count=f"{len(trace.get('fusion') or [])} candidates",
        ),
        _details("5. Reranking", _rerank_section(trace), count=rerank.get("status", "")),
        _details(
            "6. Final selected context",
            _final_section(trace),
            count=f"{len(trace.get('final') or [])} chunks",
        ),
        _details(
            "7. Excluded or filtered candidates",
            _exclusion_section(trace),
            count=f"{len(trace.get('exclusions') or [])} with a recorded stage",
        ),
        _details(
            "8. Timings and settings",
            ui.note("Stage timings: " + escape(timing_text))
            + _table(
                ["Setting", "Value"],
                [[escape(k), escape(str(v))] for k, v in (trace.get("settings") or {}).items()],
            ),
        ),
    ]
    technical = ui.section_title(
        "Technical details",
        "every retrieval stage as recorded - dense and sparse lists are re-run afterwards "
        "and labelled as such",
    )
    from shopsage.ui.journey import retrieval_journey

    return ui.wrap(
        head
        + error
        + request_summary(trace)
        + retrieval_journey(trace)
        + f'<div class="ss-technical">{technical}{"".join(sections)}</div>'
    )


# --- Finding saved traces -------------------------------------------------------------------


def run_options() -> list[tuple[str, str]]:
    """Every saved run (any status), marked with whether it has a trace file, plus loose files."""
    options, known = [], set()
    for record in catalog.scan_runs():
        path = trace_store.trace_path_for(record.name)
        known.add(path.name)
        flag = "trace recorded" if path.exists() else "no trace"
        options.append((f"{record.display} · {flag}", f"run:{record.name}"))
    for path in trace_store.trace_files():
        if path.name not in known:
            options.append((f"trace file · {path.name}", f"file:{path.name}"))
    return options


def traces_for(option: str | None) -> tuple[list[dict], str]:
    """(traces, message) for a run or trace-file option. Never re-runs anything."""
    if not option:
        return [], "Choose a run or trace file."
    kind, _, name = option.partition(":")
    path = trace_store.trace_path_for(name) if kind == "run" else trace_store.trace_dir() / name
    if not path.exists():
        return [], NOT_RECORDED
    traces, skipped = trace_store.load_traces(path)
    message = f"{len(traces)} traces in {path.name}" + (
        f" ({skipped} unreadable lines skipped)" if skipped else ""
    )
    return traces, message


TRACE_TAB_ID = "retrieval-trace"


def option_label(option: str | None) -> str:
    """'run:2026...-answers.json' -> '2026...-answers.json' (for the selection summary)."""
    if not option:
        return ""
    return option.partition(":")[2] or option


def selection_html(
    source: str,
    option: str | None,
    question: str | None,
    available: int | None = None,
    message: str = "",
    tone: str = "",
) -> str:
    """
    The guided selection: 1 data source -> 2 run or session -> 3 question -> 4 trace, with
    the state of each step, and an optional note under it (`message` is escaped).
    """
    playground = source == PLAYGROUND_SOURCE
    if playground:
        has_run = bool(available)
        run_value = (
            f"this server session · {available} turn(s)" if available else "no turn traced yet"
        )
    else:
        has_run = bool(option)
        run_value = option_label(option) or "choose a run or trace file"
    has_question = has_run and question is not None
    steps = [
        ("Data source", source, "done"),
        ("Run or session", run_value, "done" if has_run else "active"),
        (
            "Question",
            (question or "")[:90] if has_question else "choose a question",
            "done" if has_question else ("active" if has_run else "todo"),
        ),
        (
            "Trace",
            "shown below" if has_question else "appears below",
            "done" if has_question else "todo",
        ),
    ]
    if has_question:  # the numbered controls already show the selection
        return ui.wrap(f'<p class="ss-small-note">{escape(message)}</p>') if message else ""
    note_html = ui.note(escape(message), tone) if message else ""
    return ui.wrap(ui.stepper(steps) + note_html)


def question_choices(traces: list[dict]) -> list[tuple[str, int]]:
    return [
        (
            f"{t['question'][:100]}"
            + ("" if t.get("status") == "complete" else f" [{t.get('status')}]"),
            i,
        )
        for i, t in enumerate(traces)
    ]


def open_trace(kind: str, option: str | None, index: int | None, session: SessionTraces):
    """
    Updates (source, run, question, message, view) that show one saved trace in this tab -
    used by the Answer observability tab to open the same run and question here.
    """
    import gradio as gr

    if kind == PLAYGROUND_SOURCE:
        items = list(session.items)
        ok = index is not None and 0 <= index < len(items)
        return (
            gr.update(value=PLAYGROUND_SOURCE),
            gr.update(choices=[], value=None, interactive=False),
            gr.update(choices=session.choices(), value=index if ok else None),
            selection_html(
                PLAYGROUND_SOURCE, None, items[index]["question"] if ok else None, len(items)
            ),
            trace_html(items[index]) if ok else memory_gone_view(),
        )
    traces, text = traces_for(option)
    ok = index is not None and 0 <= index < len(traces)
    return (
        gr.update(value=RUNS_SOURCE),
        gr.update(choices=run_options(), value=option, interactive=True),
        gr.update(choices=question_choices(traces), value=index if ok else None),
        selection_html(
            RUNS_SOURCE, option, traces[index]["question"] if ok else None, message=text
        ),
        trace_html(traces[index]) if ok else not_recorded_view(text),
    )


START_VIEW = (
    "Pick a data source, then an evaluation run or this session's playground, then a "
    "question. Runs saved before tracing was added have no trace; nothing is ever re-run "
    "to reconstruct one."
)
MEMORY_ONLY = "Playground traces are kept for the last 20 turns of this server session only."


def not_recorded_view(text: str) -> str:
    """The view when a run has no trace (or a file cannot be read): why, in plain words."""
    return ui.empty_state("No trace to show", escape(text), "clock", "warn")


def start_view(title: str = "Choose what to inspect") -> str:
    return ui.empty_state(title, START_VIEW, "activity")


def memory_gone_view() -> str:
    return ui.empty_state("That trace is no longer in memory", MEMORY_ONLY, "clock", "warn")


def first_traced_option(options: list[tuple[str, str]]) -> str | None:
    """The first run with a trace file (or a loose trace file), else None."""
    return next(
        (v for label, v in options if "trace recorded" in label or v.startswith("file:")), None
    )


def playground_note(count: int) -> str:
    if count:
        return f"{count} playground turn(s) traced in this server session (memory only)."
    return (
        "No playground turn has been traced in this server session yet. Ask a question in "
        "the Chat playground, then come back here."
    )


def build_selector(prefix: str, render_view: bool = True):
    """
    The guided selection controls shared by both Observability views: data source, run or
    session, question, refresh. Returns (source, run, question, refresh, message, view).
    """
    import gradio as gr

    with (
        gr.Group(elem_classes="ss-selector"),
        gr.Row(equal_height=False, elem_classes="ss-toolbar"),
    ):
        source = gr.Radio(
            [RUNS_SOURCE, PLAYGROUND_SOURCE],
            value=RUNS_SOURCE,
            label="1 · Data source",
            scale=2,
            min_width=220,
        )
        run = gr.Dropdown(
            label="2 · Evaluation run or trace file",
            choices=[],
            filterable=True,
            scale=3,
            min_width=240,
        )
        question = gr.Dropdown(
            label="3 · Question", choices=[], filterable=True, scale=4, min_width=260
        )
        refresh = gr.Button(
            "Refresh",
            size="sm",
            scale=0,
            min_width=100,
            elem_id=f"ss-refresh-{prefix}",
            variant="secondary",
        )
    message = gr.HTML(selection_html(RUNS_SOURCE, None, None))
    view = gr.HTML(start_view(), render=render_view)
    return source, run, question, refresh, message, view


def build_trace_tab(session: SessionTraces):
    """
    Build the Retrieval trace tab inside the caller's gr.Tab. Returns (loader, outputs,
    controls) - controls let another tab open a given trace here (see open_trace).
    """
    import gradio as gr

    source, run, question, refresh, message, view = build_selector("traces")

    def load():
        options = run_options()
        with_trace = first_traced_option(options)
        return gr.update(choices=options, value=with_trace), *pick_run(with_trace)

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
                trace_html(items[0])
                if items
                else ui.empty_state("No playground turn yet", escape(note), "message"),
            )
        return (
            gr.update(choices=run_options(), value=None, interactive=True),
            gr.update(choices=[], value=None),
            selection_html(RUNS_SOURCE, None, None),
            start_view("Choose a run"),
        )

    def pick_run(option):
        traces, text = traces_for(option)
        if not traces:  # one message, in the view (not repeated above it)
            return (
                gr.update(choices=[], value=None),
                selection_html(RUNS_SOURCE, option, None),
                not_recorded_view(text) if option else start_view("Choose a run"),
            )
        return (
            gr.update(choices=question_choices(traces), value=0),
            selection_html(RUNS_SOURCE, option, traces[0]["question"], message=text),
            trace_html(traces[0]),
        )

    def pick_question(kind, option, index):
        if kind == PLAYGROUND_SOURCE:
            items = list(session.items)
            ok = index is not None and 0 <= index < len(items)
            return (
                selection_html(kind, None, items[index]["question"] if ok else None, len(items)),
                trace_html(items[index])
                if ok
                else (memory_gone_view() if index is not None else start_view("Choose a question")),
            )
        traces, text = traces_for(option)
        ok = index is not None and 0 <= index < len(traces)
        if ok:
            view_html = trace_html(traces[index])
        elif not traces:
            view_html = not_recorded_view(text)
        else:
            view_html = start_view("Choose a question")
        return (
            selection_html(kind, option, traces[index]["question"] if ok else None, message=text),
            view_html,
        )

    source.input(pick_source, source, [run, question, message, view])
    refresh.click(pick_source, source, [run, question, message, view])
    run.input(pick_run, run, [question, message, view])
    question.input(pick_question, [source, run, question], [message, view])
    controls = {
        "source": source,
        "run": run,
        "question": question,
        "message": message,
        "view": view,
    }
    return load, [run, question, message, view], controls
