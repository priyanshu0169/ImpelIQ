"""
Stakeholder overview: one page with the knowledge base identity and the headline
retrieval and answer metrics of a chosen reference run, each next to its baseline with
the difference, the noise band verdict and the number of questions behind it.

Built only from saved evaluation runs (evaluation/results, evaluation/baselines) and a
read-only scan of the store: opening this tab never calls the AI gateway.

By default the reference run is the newest *complete* run on the baseline's test set,
so incomplete runs (gateway errors) never become headline numbers. Any complete run
can be chosen instead.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from datetime import datetime
from html import escape

from shopsage.evaluation import run_catalog as catalog
from shopsage.evaluation.compare import compare_runs
from shopsage.ui import components as ui
from shopsage.ui.knowledge import CorpusCache
from shopsage.ui.runs_tab import question_breakdown

KIND_TEXT = {
    "retrieval": (
        "Retrieval quality",
        "Did the right pages come back, and how high were they ranked? No answer is generated.",
    ),
    "answers": (
        "Answer quality",
        "Full answers graded 1-5 by an LLM judge against a reference answer and the retrieved text.",
    ),
}


def _run_facts(record: catalog.RunRecord, role: str) -> str:
    data = record.data
    dataset = data.get("dataset") or {}
    corpus = data.get("corpus") or {}
    models = data.get("models") or {}
    model_text = ", ".join(f"{k} {v}" for k, v in models.items() if v) or "not recorded"
    tests = f"{record.tests:,} questions" if record.tests is not None else "n/a"
    if record.kind == "answers" and record.graded is not None:
        tests += f" · {record.graded:,} graded · {record.errors:,} errors"
    return ui.facts(
        [
            ui.fact(role, escape(record.label or record.name), escape(record.name)),
            ui.fact("Run date", escape(record.created_at.replace("T", " ") or "n/a")),
            ui.fact("Test set", tests, escape(f"fingerprint {dataset.get('fingerprint', 'n/a')}")),
            ui.fact(
                "Knowledge base when run",
                escape(f"{corpus.get('chunks', 'n/a')} chunks") if corpus else "not recorded",
                escape(corpus.get("collection", "")) if corpus else "",
            ),
            ui.fact(
                "Models",
                escape(models.get("judge" if record.kind == "answers" else "utility", "n/a")),
                escape(model_text),
            ),
        ]
    )


def kind_section(
    kind: str,
    current: catalog.RunRecord | None,
    reference: catalog.RunRecord | None,
    live_chunks: int | None = None,
) -> str:
    """The HTML for one kind of evaluation: run facts, metric table and caveats."""
    title, subtitle = KIND_TEXT[kind]
    head = ui.section_title(title, subtitle)
    if current is None:
        return ui.wrap(
            head
            + ui.note(
                f"No complete {kind} run has been saved yet, so there is nothing to show.", "warn"
            )
        )
    notes: list[str] = []
    if reference is None:
        notes.append(
            ui.note("No baseline or comparison run is selected: differences are n/a.", "warn")
        )
    else:
        comparison = compare_runs(reference.data, current.data, reference.name, current.name)
        for warning in comparison.warnings:
            notes.append(ui.note("Not like for like: " + escape(warning), "warn"))
        if comparison.setting_changes:
            notes.append(
                ui.note(
                    "Settings that differ from the comparison run: "
                    + escape("; ".join(comparison.setting_changes))
                )
            )
    recorded = (current.data.get("corpus") or {}).get("chunks")
    if live_chunks is not None and recorded is not None and recorded != live_chunks:
        notes.append(
            ui.note(
                f"This run was recorded against {recorded:,} chunks; the store now holds "
                f"{live_chunks:,}. Results may not describe the current knowledge base.",
                "warn",
            )
        )
    rows = catalog.metric_rows(kind, current, reference)
    reference_name = (reference.label or reference.name) if reference else "comparison"
    table = ui.metric_table(rows, "This run", f"vs {reference_name}")
    legend = (
        '<p class="ss-muted" style="font-size:12.5px;margin:6px 2px">'
        "n = questions behind each number. A difference inside the noise band (measured by "
        "repeating an unchanged run) is reported as within noise, not as a win or a loss. "
        "n/a = not recorded in that run.</p>"
    )
    return ui.wrap(head + _run_facts(current, "Reference run") + table + legend + "".join(notes))


# --- Operations summary: health, knowledge, performance, attention, activity --------------------


async def system_checks(services) -> list[tuple[str, str, str]]:
    """
    The same local checks as /health/ready - Qdrant, the knowledge collection, the history
    store - as (name, state, detail). The AI gateway is never probed: it is metered.
    """

    async def check(name, probe, describe=lambda _: ""):
        started = time.perf_counter()
        try:
            value = await asyncio.wait_for(probe(), timeout=3)
        except Exception as error:  # noqa: BLE001 - reported as down, never raised
            return (name, "bad", type(error).__name__)
        ms = round((time.perf_counter() - started) * 1000)
        return (name, "ok", describe(value) or f"{ms} ms")

    site_id = services.profile.identity.site_id
    checks = await asyncio.gather(
        check("Qdrant", services.store.ping),
        check(
            "Knowledge collection",
            lambda: services.store.count(site_id),
            lambda n: f"{n:,} chunks" if n else "",
        ),
        check("Conversation store", services.conversations.ping),
    )
    results = list(checks)
    # An empty collection answers the ping but cannot answer questions.
    name, state, detail = results[1]
    if state == "ok" and detail.endswith(" ms"):
        results[1] = (name, "bad", "empty - run ingestion")
    return results


GATEWAY = ("AI gateway", "", "not probed: metered")

HEALTH_TEXT = {
    "Qdrant": (
        "database",
        "The vector database that holds the knowledge base. If it is down, nothing can be searched.",
    ),
    "Knowledge collection": (
        "layers",
        "This site's searchable passages. Empty or missing means questions cannot be answered.",
    ),
    "Conversation store": (
        "message",
        "Keeps recent messages so follow-up questions make sense. Answers still work without it.",
    ),
    "AI gateway": (
        "cloud",
        "Runs the language and embedding models. Not probed from here because every check "
        "spends budget, so its state is unknown until a question is asked.",
    ),
}


def _detail_text(name: str, state: str, detail: str) -> str:
    if name == "AI gateway":
        return "Not checked: it is metered"
    if state == "bad":
        return (
            f"Not responding ({detail})"
            if not detail.startswith("empty")
            else "Empty: run ingestion"
        )
    if detail.endswith(" ms"):
        return f"Responded in {detail}"
    return detail.replace("chunks", "passages searchable")


def overall_health(checks: list[tuple[str, str, str]]) -> tuple[str, str, str]:
    """(state, headline, explanation) for the whole assistant, from the local checks only."""
    states = {name: state for name, state, _ in checks}
    if states.get("Qdrant") == "bad" or states.get("Knowledge collection") == "bad":
        return (
            "bad",
            "The assistant cannot answer questions right now",
            "Its knowledge base is unavailable. Open Attention required below for what to do.",
        )
    if any(state in ("bad", "warn") for state in states.values()):
        return (
            "warn",
            "The assistant is running with reduced capability",
            "Search works, but a supporting service is not responding.",
        )
    return (
        "ok",
        "Local systems are healthy",
        "Search and storage respond normally. The AI gateway is not probed from here.",
    )


def status_html(checks: list[tuple[str, str, str]], checked_at: str) -> str:
    """Is the assistant working? Overall status, then each component in plain words."""
    state, headline, explanation = overall_health(checks)
    mark = {"ok": "check-circle", "warn": "alert", "bad": "x-circle"}[state]
    hero = (
        f'<div class="ss-hero {state}" role="status"><div class="badge-ic">{ui.icon(mark, 22)}</div>'
        f'<div class="txt"><h3>{escape(headline)}</h3><p>{escape(explanation)}</p></div>'
        f'<div class="when">Checked at {escape(checked_at)} · local checks only</div></div>'
    )
    cards = []
    for name, card_state, detail in [*checks, GATEWAY]:
        icon_name, meaning = HEALTH_TEXT.get(name, ("server", ""))
        cards.append(
            ui.health_card(
                name, card_state, _detail_text(name, card_state, detail), meaning, icon_name
            )
        )
    return ui.wrap(hero + f'<div class="ss-health">{"".join(cards)}</div>')


def _when(record: catalog.RunRecord) -> str:
    return record.created_at.replace("T", " ")[:16] or "date not recorded"


def _source(record: catalog.RunRecord) -> str:
    return escape(f"{record.label or record.name} · {_when(record)}")


PASS_RATE_HELP = {
    "retrieval": "A question passes when every expected keyword and an expected page are in the "
    "top results; an unanswerable question passes when nothing is retrieved.",
    "answers": "A question passes when the judge scores both accuracy and groundedness 4 or more "
    "out of 5; errors count as failures.",
}


def _quality_card(kind: str, record: catalog.RunRecord | None, live_chunks: int | None) -> str:
    label = "Retrieval quality" if kind == "retrieval" else "Answer quality"
    icon_name = "target" if kind == "retrieval" else "sparkles"
    if record is None:
        return ui.kpi(
            label, "Not available", "no complete evaluation run saved", icon_name=icon_name,
            help_text=PASS_RATE_HELP[kind],
        )  # fmt: skip
    value = catalog.metric_value(record.data, "pass_rate")
    shown = "Not available" if value is None else f"{value:.1f}% passed"
    tests = f"{record.tests:,} questions · " if record.tests is not None else ""
    source = f"{tests}{_source(record)}"
    recorded = (record.data.get("corpus") or {}).get("chunks")
    if live_chunks is not None and recorded is not None and recorded != live_chunks:
        source += f"<br>measured on {recorded:,} chunks (now {live_chunks:,})"
    if value is not None:
        source = ui.meter(value, "percent", ui.tone(value, "percent")) + source
    return ui.kpi(
        label, shown, source, ui.tone(value, "percent"), icon_name=icon_name,
        help_text=PASS_RATE_HELP[kind],
    )  # fmt: skip


def last_ingested(corpus) -> str | None:
    """The newest ingested_at among the stored passages (when they were last indexed)."""
    if corpus is None:
        return None
    stamps = [
        str(chunk.get("ingested_at"))
        for doc in corpus.documents.values()
        for chunk in doc.chunks
        if chunk.get("ingested_at")
    ]
    return max(stamps) if stamps else None


def local_time(stamp: str | None) -> datetime | None:
    """ISO timestamp -> naive local time (aware stamps are converted; naive ones are local)."""
    if not stamp:
        return None
    try:
        value = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return value.astimezone().replace(tzinfo=None) if value.tzinfo else value


def _show(moment: datetime | None) -> str:
    return moment.strftime("%Y-%m-%d %H:%M") if moment else "not recorded"


def crawl_history(snapshot_root, site_id: str) -> dict:
    """
    Completed crawl snapshots (newest first) and unfinished ones, read from the snapshot
    manifests. Read-only; an unreadable folder is skipped, never repaired.
    """
    from shopsage.ingestion.snapshots import PARTIAL_SUFFIX, list_snapshots

    try:
        snapshots = list_snapshots(snapshot_root, site_id)
    except Exception:  # noqa: BLE001 - activity is optional; the page still renders
        snapshots = []
    crawls = []
    for snapshot in reversed(snapshots):
        manifest = snapshot.manifest
        sources = manifest.get("sources") or {}
        crawls.append(
            {
                "id": snapshot.id,
                "started": local_time(manifest.get("created_at")),
                "finished": local_time(manifest.get("finished_at")),
                "documents": snapshot.document_count,
                "skipped": sum(int(s.get("skipped", 0)) for s in sources.values()),
                "failed": sum(int(s.get("failed", 0)) for s in sources.values()),
            }
        )
    folder = snapshot_root / site_id
    try:
        partial = (
            sorted(p.name for p in folder.glob(f"*{PARTIAL_SUFFIX}")) if folder.is_dir() else []
        )
    except OSError:
        partial = []
    return {"crawls": crawls, "partial": partial}


def knowledge_html(corpus, collection_state: str = "ok", crawls: dict | None = None) -> str:
    """What does the assistant know? Live counts from the store and the latest crawl."""
    if corpus is None:
        documents = chunks = "Not available"
        per_doc = ""
    else:
        documents = f"{len(corpus.documents):,}"
        chunks = f"{corpus.chunks:,}"
        per_doc = (
            f" · about {corpus.chunks / len(corpus.documents):.1f} per document"
            if corpus.documents
            else ""
        )
    ingested = local_time(last_ingested(corpus))
    latest = ((crawls or {}).get("crawls") or [None])[0]
    status_word = {
        "ok": ("Ready", "ss-ok"),
        "bad": ("Unavailable", "ss-bad"),
    }.get(collection_state, ("Not checked", "ss-neutral"))
    if corpus is not None and corpus.chunks == 0:
        status_word = ("Empty", "ss-bad")
    crawl_text = (
        f"{latest['documents']:,} pages captured · {latest['failed']:,} failed · "
        f"{latest['skipped']:,} skipped"
        if latest
        else "no completed crawl snapshot found"
    )
    cards = [
        ui.kpi(
            "Documents indexed", documents, "pages and site documents · live",
            icon_name="file", help_text="Each web page or site document the assistant can quote from.",
        ),
        ui.kpi(
            "Searchable passages", chunks, f"live{per_doc}",
            icon_name="layers",
            help_text="Documents are split into passages (chunks); the assistant searches passages, "
            "not whole pages, so it can quote the exact part that answers a question.",
        ),
        ui.kpi(
            "Last ingestion", escape(_show(ingested)), "when passages were last indexed",
            icon_name="clock",
        ),
        ui.kpi(
            "Latest crawl", escape(_show(latest["finished"])) if latest else "Not available",
            escape(crawl_text), "warn" if latest and latest["failed"] else "", icon_name="globe",
        ),
    ]  # fmt: skip
    aside = ui.chip(*status_word)
    return ui.card(
        "What the assistant knows",
        ui.kpis(cards) + ui.goto("Explore the knowledge base", "knowledge"),
        "read live from the knowledge base",
        "book",
        f'<span class="ss-muted" style="font-size:12.5px;margin-right:6px">Knowledge base</span>{aside}',
    )


def key_metrics_html(
    corpus,
    retrieval: catalog.RunRecord | None,
    answers: catalog.RunRecord | None,
    records: list[catalog.RunRecord] | None = None,
    collection_state: str = "ok",
    crawls: dict | None = None,
) -> str:
    """
    The headline numbers: what the assistant knows (live counts) and how well it performs
    (saved evaluation results, each sourced, plus coverage).
    """
    live = corpus.chunks if corpus is not None else None
    dated = sorted(
        (r for r in records or [] if r.created_at and not r.is_baseline),
        key=lambda r: r.created_at,
        reverse=True,
    )
    reference = answers or retrieval
    categories = len(reference.data.get("categories") or {}) if reference else 0
    coverage_value = (
        f"{reference.tests:,} <small>questions</small>"
        if reference and reference.tests
        else "Not available"
    )
    last = dated[0] if dated else None
    coverage_sub = (
        f"{categories} topic categories · {len(dated)} saved runs"
        if reference
        else "no complete evaluation run saved"
    )
    if last is not None:
        coverage_sub += f" · last run {_when(last)}" + (
            " (incomplete)" if last.status == catalog.INCOMPLETE else ""
        )
    cards = [
        _quality_card("retrieval", retrieval, live),
        _quality_card("answers", answers, live),
        ui.kpi(
            "Evaluation coverage", coverage_value, escape(coverage_sub), icon_name="list",
            help_text="How many test questions the headline results are based on. More questions "
            "and more categories make the numbers more trustworthy.",
        ),
    ]  # fmt: skip
    notes = ""
    if retrieval is not None and answers is not None and retrieval.name != answers.name:
        same_set = bool(retrieval.fingerprint) and retrieval.fingerprint == answers.fingerprint
        notes = (
            '<p class="ss-runs-note">Retrieval and answer quality come from <strong>two '
            "different saved runs</strong>, "
            + ("on the same test set." if same_set else "on <strong>different test sets</strong>.")
            + "</p>"
        )
    performance = ui.card(
        "How well it performs",
        ui.kpis(cards) + notes + ui.goto("See every metric explained", "quality/scorecard"),
        "saved evaluation runs · historical, not live traffic",
        "gauge",
    )
    return ui.wrap(
        '<div class="ss-pair">'
        + knowledge_html(corpus, collection_state, crawls)
        + performance
        + "</div>"
    )


GOTO = {
    "Quality → Runs & comparison": "quality/runs",
    "Knowledge → Data quality": "knowledge",
    "Quality → Advanced metrics": "quality/advanced-metrics",
    "Observability": "observability",
    "Quality → Scorecard": "quality/scorecard",
    "Knowledge": "knowledge",
    "Chat playground": "playground",
}


def attention_items(
    records: list[catalog.RunRecord],
    corpus,
    traced: set[str],
    reference_chunks: dict[str, int | None] | None = None,
) -> list[dict]:
    """
    What needs a look, each item built only from saved runs, trace files and the store.
    Returns dicts with tone (warn/bad/info), title, detail and where (the place to act).
    """
    items: list[dict] = []
    dated = sorted((r for r in records if r.created_at), key=lambda r: r.created_at, reverse=True)
    incomplete = [r for r in dated if r.status == catalog.INCOMPLETE]
    if dated and dated[0].status == catalog.INCOMPLETE:
        newest = dated[0]
        items.append(
            {
                "tone": "warn",
                "title": "The most recent evaluation run is incomplete",
                "detail": f"{newest.name} ({_when(newest)}): {newest.reason or 'no reason recorded'}",
                "where": "Quality → Runs & comparison",
            }
        )
    elif incomplete:
        items.append(
            {
                "tone": "warn",
                "title": f"{len(incomplete)} incomplete evaluation run(s)",
                "detail": f"Newest: {incomplete[0].name} - {incomplete[0].reason or 'no reason recorded'}. "
                "Kept out of the headline numbers.",
                "where": "Quality → Runs & comparison",
            }
        )
    unreadable = [r for r in records if r.status == catalog.UNREADABLE]
    if unreadable:
        items.append(
            {
                "tone": "bad",
                "title": f"{len(unreadable)} saved run file(s) cannot be read",
                "detail": ", ".join(r.name for r in unreadable[:3]),
                "where": "Quality → Runs & comparison",
            }
        )
    if corpus is not None:
        status = Counter(
            doc.published_date_status or "unknown" for doc in corpus.documents.values()
        )
        untrusted, missing = status.get("untrusted", 0), status.get("not_extracted", 0)
        if untrusted or missing:
            items.append(
                {
                    "tone": "info",
                    "title": "Publication dates need review",
                    "detail": f"{untrusted:,} untrusted and {missing:,} not extracted out of "
                    f"{len(corpus.documents):,} documents - recency answers rely on them.",
                    "where": "Knowledge → Data quality",
                }
            )
        live = corpus.chunks
        for kind, recorded in (reference_chunks or {}).items():
            if recorded is not None and recorded != live:
                items.append(
                    {
                        "tone": "warn",
                        "title": f"The {kind} reference run used a different knowledge base",
                        "detail": f"Recorded against {recorded:,} chunks; the store now holds {live:,}.",
                        "where": "Quality → Advanced metrics",
                    }
                )
    complete = [r for r in records if r.status == catalog.COMPLETE and not r.is_baseline]
    with_traces = [r for r in complete if r.name in traced]
    if complete and not with_traces:
        items.append(
            {
                "tone": "info",
                "title": "No saved run has retrieval or answer traces yet",
                "detail": f"All {len(complete)} complete runs predate tracing, so Observability "
                "shows 'not recorded' for them. The next evaluation run records traces.",
                "where": "Observability",
            }
        )
    return items


def system_attention(
    checks: list[tuple[str, str, str]],
    chosen: dict,
    crawls: dict | None = None,
) -> list[dict]:
    """Issues from the live checks, missing evaluation results and crawl records - facts only."""
    items: list[dict] = []
    for name, state, detail in checks:
        if state != "bad":
            continue
        if name == "Knowledge collection":
            title = (
                "The knowledge collection is empty"
                if detail.startswith("empty")
                else "The knowledge collection is unavailable"
            )
            items.append(
                {
                    "tone": "bad",
                    "title": title,
                    "detail": "The assistant cannot answer from the knowledge base until it is "
                    "indexed and reachable."
                    + ("" if detail.startswith("empty") else f" ({detail})"),
                    "where": "Knowledge",
                }
            )
        else:
            items.append(
                {
                    "tone": "bad",
                    "title": f"{name} is not responding",
                    "detail": f"The local check failed ({detail}).",
                    "where": "Overview",
                }
            )
    for kind, record in chosen.items():
        if record is None:
            items.append(
                {
                    "tone": "warn",
                    "title": f"No complete {'retrieval' if kind == 'retrieval' else 'answer'} evaluation result",
                    "detail": "No complete run of this kind is saved, so its quality numbers are "
                    "Not available.",
                    "where": "Quality → Runs & comparison",
                }
            )
    for crawl in (crawls or {}).get("crawls", [])[:1]:
        if crawl["failed"]:
            items.append(
                {
                    "tone": "warn",
                    "title": f"{crawl['failed']:,} page(s) failed in the latest crawl",
                    "detail": f"Crawl {crawl['id']}: those pages could not be fetched, so their "
                    "content may be missing or out of date.",
                    "where": "Knowledge",
                }
            )
    partial = (crawls or {}).get("partial") or []
    if partial:
        items.append(
            {
                "tone": "info",
                "title": f"{len(partial)} unfinished crawl folder(s)",
                "detail": "A crawl was still running or stopped before it finished: "
                + ", ".join(partial[:2]),
                "where": "Knowledge",
            }
        )
    return items


TONE_ICONS = {"bad": "x-circle", "warn": "alert", "info": "info"}


def attention_html(items: list[dict]) -> str:
    important = sum(1 for item in items if item["tone"] in ("bad", "warn"))
    if not items:
        body = ui.callout(
            "Nothing needs attention in the saved runs, traces or the store.",
            "",
            "ok",
            "check-circle",
        )
    else:
        rows = []
        for item in items:
            tone = item["tone"] if item["tone"] in TONE_ICONS else "info"
            target = GOTO.get(item["where"])
            action = (
                ui.goto(f"Go to {item['where']}", target)
                if target
                else (f'<div class="where">{escape(item["where"])}</div>')
            )
            rows.append(
                f'<li><span class="lead {tone}">{ui.icon(TONE_ICONS[tone], 15)}</span>'
                f'<div><div class="t">{escape(item["title"])}</div>'
                f'<div class="d">{escape(item["detail"])}</div>{action}</div></li>'
            )
        body = f'<ul class="ss-list">{"".join(rows)}</ul>'
    summary = f"{important} issue(s) · {len(items) - important} note(s)" if items else "all clear"
    return ui.card("Attention required", body, escape(summary), "alert")


def _run_event(r: catalog.RunRecord) -> dict:
    tone = {"complete": "ok", "incomplete": "warn", "unreadable": "bad"}.get(r.status, "")
    kind = "Retrieval" if r.kind == "retrieval" else "Answer"
    return {
        "sort": local_time(r.created_at) or datetime.min,
        "title": f"{kind} evaluation · {r.label or r.name}",
        "detail": question_breakdown(r)
        or (f"{r.tests:,} questions" if r.tests is not None else ""),
        "when": _when(r),
        "tone": tone,
        "chip": ui.status_chip(r.status),
    }


def activity_events(
    records: list[catalog.RunRecord], corpus=None, crawls: dict | None = None
) -> list[dict]:
    """Evaluation runs, crawls and the latest indexing, newest first - recorded events only."""
    events = [_run_event(r) for r in records if r.created_at and not r.is_baseline]
    for crawl in (crawls or {}).get("crawls", []):
        events.append(
            {
                "sort": crawl["finished"] or crawl["started"] or datetime.min,
                "title": "Website crawl completed",
                "detail": f"{crawl['documents']:,} pages captured · {crawl['failed']:,} failed · "
                f"{crawl['skipped']:,} skipped",
                "when": _show(crawl["finished"] or crawl["started"]),
                "tone": "warn" if crawl["failed"] else "ok",
                "chip": ui.chip("crawl", "ss-info"),
            }
        )
    ingested = local_time(last_ingested(corpus))
    if ingested is not None:
        events.append(
            {
                "sort": ingested,
                "title": "Knowledge base indexed",
                "detail": f"newest passages written to the store · {corpus.chunks:,} passages now searchable",
                "when": _show(ingested),
                "tone": "ok",
                "chip": ui.chip("ingestion", "ss-info"),
            }
        )
    events.sort(key=lambda e: e["sort"], reverse=True)
    return events


def recent_runs_html(
    records: list[catalog.RunRecord],
    limit: int = 3,
    more: int = 7,
    events: list[dict] | None = None,
) -> str:
    """Recent activity as a timeline: the latest few, a few more behind 'Show more'."""
    listed = events if events is not None else activity_events(records)
    has_runs = any(r.created_at and not r.is_baseline for r in records)
    if not listed:
        body = '<p class="ss-muted">No evaluation run has been saved yet.</p>'
    else:
        body = ui.timeline(listed[:limit])
        extra = listed[limit : limit + more]
        if extra:
            body += (
                f"<details><summary>Show {len(extra)} more</summary>{ui.timeline(extra)}</details>"
            )
        if not has_runs:
            body += '<p class="ss-muted">No evaluation run has been saved yet.</p>'
    return ui.card(
        "Recent activity",
        body + ui.goto("All evaluation runs", "quality/runs"),
        "evaluations, crawls and indexing · most recent at the top",
        "activity",
    )


def _traced_runs(records: list[catalog.RunRecord]) -> set[str]:
    from shopsage.evaluation.trace_store import trace_path_for

    traced = set()
    for record in records:
        try:
            if trace_path_for(record.name).exists():
                traced.add(record.name)
        except Exception:  # noqa: BLE001 - a missing trace folder means no traces
            continue
    return traced


def _choices(records: list[catalog.RunRecord]) -> list[tuple[str, str]]:
    return [(record.display, record.name) for record in records]


async def _load_corpus(services, corpus_cache: CorpusCache):
    try:
        return await corpus_cache.get(services.store, services.profile.identity.site_id)
    except Exception:  # noqa: BLE001 - the pages still render the saved runs
        return None


def default_runs(records: list[catalog.RunRecord]) -> dict:
    """The reference run per kind: newest complete run on the accepted baseline's test set."""
    return {
        kind: catalog.default_reference(records, kind, catalog.load_baseline(kind))
        for kind in catalog.KINDS
    }


def build_overview_tab(services, corpus_cache: CorpusCache):
    """Build the Overview inside the caller's gr.Tab; returns (loader, outputs)."""
    import gradio as gr

    gr.HTML(
        ui.page_head(
            "Overview",
            "Is the assistant working, what does it know, how well does it perform, and does "
            "anything need attention?",
            [ui.badge(ui.READ_ONLY_BADGE, "safe")],
        )
    )
    status = gr.HTML(
        ui.wrap(
            '<div class="ss-hero" role="status"><div class="txt"><h3>Checking the assistant…</h3>'
            "<p>Running the local health checks and reading the knowledge base.</p></div></div>"
        )
    )
    metrics = gr.HTML()
    insights = gr.HTML()

    async def load():
        records = catalog.scan_runs()
        corpus = await _load_corpus(services, corpus_cache)
        chosen = default_runs(records)
        checks = await system_checks(services)
        crawls = crawl_history(services.settings.snapshot_path, services.profile.identity.site_id)
        recorded = {
            kind: (record.data.get("corpus") or {}).get("chunks") if record else None
            for kind, record in chosen.items()
        }
        items = system_attention(checks, chosen, crawls) + attention_items(
            records, corpus, _traced_runs(records), recorded
        )
        order = {"bad": 0, "warn": 1, "info": 2}
        items.sort(key=lambda item: order.get(item["tone"], 3))
        collection = next((s for n, s, _ in checks if n == "Knowledge collection"), "")
        events = activity_events(records, corpus, crawls)
        side = ui.wrap(
            '<div class="ss-split">'
            + attention_html(items)
            + recent_runs_html(records, limit=4, events=events)
            + "</div>"
        )
        middle = key_metrics_html(
            corpus, chosen["retrieval"], chosen["answers"], records, collection, crawls
        )
        return [status_html(checks, time.strftime("%H:%M:%S")), middle, side]

    return load, [status, metrics, insights]


def build_reference_runs(services, corpus_cache: CorpusCache):
    """
    The detailed reference-run comparison (every metric vs the accepted baseline, sample
    sizes, noise bands, models, corpus) with its run chooser - Quality -> Advanced metrics.
    Returns (loader, outputs).
    """
    import gradio as gr

    with gr.Accordion("Choose the runs compared", open=False):
        gr.Markdown(
            "Only complete runs are offered. Incomplete runs (for example runs where the AI "
            "gateway failed) and archived runs stay available in **Runs & comparison**."
        )
        with gr.Row():
            retrieval_run = gr.Dropdown(label="Retrieval: reference run", choices=[])
            retrieval_against = gr.Dropdown(label="Retrieval: compare against", choices=[])
        with gr.Row():
            answers_run = gr.Dropdown(label="Answers: reference run", choices=[])
            answers_against = gr.Dropdown(label="Answers: compare against", choices=[])
    retrieval_html = gr.HTML()
    answers_html = gr.HTML()

    def _lookup(records, name, kind):
        if name == f"baseline:{kind}":
            return catalog.load_baseline(kind)
        return next((r for r in records if r.name == name), None)

    def render(records, corpus, names):
        live = corpus.chunks if corpus is not None else None
        sections = []
        for kind in catalog.KINDS:
            run_name, against_name = names[kind]
            current = _lookup(records, run_name, kind) if run_name else None
            reference = _lookup(records, against_name, kind) if against_name else None
            sections.append(kind_section(kind, current, reference, live))
        return sections

    async def load():
        records = catalog.scan_runs()
        corpus = await _load_corpus(services, corpus_cache)
        updates, names = [], {}
        for kind in catalog.KINDS:
            baseline = catalog.load_baseline(kind)
            complete = catalog.filter_runs(records, kind, (catalog.COMPLETE,))
            current = catalog.default_reference(records, kind, baseline)
            against_choices = (
                [(f"accepted baseline ({baseline.label or kind})", baseline.name)]
                if baseline
                else []
            ) + _choices(complete)
            against = baseline.name if baseline else None
            names[kind] = (current.name if current else None, against)
            updates += [
                gr.update(choices=_choices(complete), value=current.name if current else None),
                gr.update(choices=against_choices, value=against),
            ]
        return [*updates, *render(records, corpus, names)]

    async def rerender(r_run, r_against, a_run, a_against):
        records = catalog.scan_runs()
        corpus = await _load_corpus(services, corpus_cache)
        return render(
            records, corpus, {"retrieval": (r_run, r_against), "answers": (a_run, a_against)}
        )

    selectors = [retrieval_run, retrieval_against, answers_run, answers_against]
    for selector in selectors:
        selector.input(rerender, selectors, [retrieval_html, answers_html])
    return load, [*selectors, retrieval_html, answers_html]
