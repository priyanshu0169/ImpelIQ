"""
Runs & comparison: every saved evaluation run, filterable by kind and status; open any
run question by question; compare any two runs of the same kind.

Incomplete runs (questions that errored, e.g. when the AI gateway ran out of budget)
and archived runs are hidden by default but one filter away, and they are never edited.
Errors are always reported apart from evaluation failures: an errored question was not
graded, so it is not evidence that the assistant got it wrong.
"""

from __future__ import annotations

from html import escape

import pandas as pd

from shopsage.evaluation import run_catalog as catalog
from shopsage.evaluation.compare import CATEGORY_METRICS, METRICS
from shopsage.ui import components as ui

METRIC_NAMES = {
    "pass_rate": "Pass rate",
    "url_mrr": "Page MRR",
    "url_ndcg": "Page nDCG",
    "url_hit_rate": "Page hit rate",
    "mrr": "Keyword MRR",
    "ndcg": "Keyword nDCG",
    "keyword_coverage": "Keyword coverage",
    "refusal_accuracy": "Refusal accuracy (pre-LLM)",
    "accuracy": "Accuracy",
    "completeness": "Completeness",
    "relevance": "Relevance",
    "groundedness": "Groundedness",
    "citation_hit_rate": "Citation hit rate",
    "false_refusal_rate": "False refusal rate",
    "p50_latency_ms": "Latency p50",
    "p90_latency_ms": "Latency p90",
    "errors": "Errors (not graded)",
}
TECHNIQUES = (
    "query_rewriting",
    "multi_query",
    "hybrid_search",
    "metadata_filtering",
    "reranking",
    "context_compression",
)
QUESTION_FILTERS = ["all", "fail", "error", "pass"]


def all_metrics(kind: str) -> list[tuple[str, str]]:
    """Every metric compare.py tracks for a kind (with its noise band), readable names."""
    return [(name, METRIC_NAMES.get(name, name)) for name, _, _ in METRICS.get(kind, [])]


def question_breakdown(record: catalog.RunRecord) -> str:
    """'90 passed · 6 failed · 0 errors' (+ missing), from the saved rows - never mixed."""
    counts = record.counts
    if counts is None:
        return ""
    text = f"{counts.passed:,} passed · {counts.failed:,} failed · {counts.errors:,} errors"
    if counts.missing:
        text += f" · {counts.missing:,} without results"
    return text


def runs_frame(records: list[catalog.RunRecord]) -> pd.DataFrame:
    rows = []
    for record in records:
        settings = record.data.get("settings") or {}
        off = [name.replace("_", " ") for name in TECHNIQUES if settings and not settings.get(name)]
        graded_rate = (
            catalog.graded_pass_rate(record.data)
            if record.kind == "answers" and record.data
            else None
        )
        rows.append(
            {
                "run": record.name,
                "status": record.status,
                "why": record.reason,
                "kind": record.kind or "",
                "label": record.label,
                "created": record.created_at.replace("T", " "),
                "questions": record.tests,
                "failed": record.counts.failed if record.counts else None,
                "errors": record.counts.errors if record.counts else None,
                "pass rate %": ui.round_value(catalog.metric_value(record.data, "pass_rate"), 1)
                if record.data
                else None,
                "pass rate excl. errors %": ui.round_value(graded_rate, 1)
                if record.errors
                else None,
                "test set": record.fingerprint or "not recorded",
                "techniques off": ", ".join(off) or ("all on" if settings else "not recorded"),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "run",
            "status",
            "why",
            "kind",
            "label",
            "created",
            "questions",
            "failed",
            "errors",
            "pass rate %",
            "pass rate excl. errors %",
            "test set",
            "techniques off",
        ],
    )


def _count(value) -> str:
    """A whole number for display; blank when not applicable (pandas turns None into NaN)."""
    return "" if value is None or pd.isna(value) else f"{int(value):,}"


def runs_table_html(records: list[catalog.RunRecord]) -> str:
    """The saved-runs list: one row per run, with its status chip and why."""
    if not records:
        return ui.wrap(
            ui.note("No saved run matches these filters. Tick more statuses to widen the list.")
        )
    frame = runs_frame(records)
    shown = pd.DataFrame(
        {
            "Run": [
                f"<b>{escape(row['label'] or '(no label)')}</b>"
                f'<span class="ss-small">{escape(row["run"])}</span>'
                for _, row in frame.iterrows()
            ],
            "Status": [
                ui.status_chip(row["status"])
                + (f'<span class="ss-small">{escape(row["why"])}</span>' if row["why"] else "")
                for _, row in frame.iterrows()
            ],
            "Kind": frame["kind"],
            "Created": frame["created"],
            "Questions": [_count(value) for value in frame["questions"]],
            "Failed": [_count(value) for value in frame["failed"]],
            "Errors": [_count(value) for value in frame["errors"]],
            "Pass rate %": frame["pass rate %"],
            "Excl. errors %": frame["pass rate excl. errors %"],
            "Test set": frame["test set"],
            "Techniques off": frame["techniques off"],
        }
    )
    return ui.wrap(
        ui.html_table(
            shown,
            numeric=("Questions", "Failed", "Errors", "Pass rate %", "Excl. errors %"),
            html_columns=("Run", "Status"),
            max_height=420,
            missing="",
        )
    )


def _settings_text(settings: dict) -> str:
    if not settings:
        return "not recorded"
    on = [name.replace("_", " ") for name in TECHNIQUES if settings.get(name)]
    return f"{', '.join(on) or 'no techniques'} · top {settings.get('top_k', '?')}"


def run_details_html(record: catalog.RunRecord) -> str:
    data = record.data
    head = (
        '<div class="ss-header">'
        f"<h2>{escape(record.label or record.name)}</h2>"
        f'<span class="ss-sub">{escape(record.name)} · {escape(record.kind or "")}</span> '
        f"{ui.status_chip(record.status)}</div>"
    )
    if record.status == catalog.UNREADABLE:
        return ui.wrap(head + ui.note(escape(record.reason), "bad"))
    status = ""
    if record.status == catalog.INCOMPLETE:
        rate = catalog.graded_pass_rate(data)
        rate_text = ui.format_value(rate, "percent")
        status = ui.note(
            f"<b>Incomplete run.</b> {escape(record.reason)}. Its stored pass rate counts those "
            f"errors as failures; over the graded questions only, the pass rate is {rate_text}. "
            "It is excluded from the Overview and from default comparisons.",
            "warn",
        )
    elif record.status == catalog.ARCHIVED:
        status = ui.note(f"<b>Archived run.</b> {escape(record.reason)}.")
    models = data.get("models") or {}
    corpus = data.get("corpus") or {}
    dataset = data.get("dataset") or {}
    facts = ui.facts(
        [
            ui.fact("Created", escape(record.created_at.replace("T", " ") or "n/a")),
            ui.fact(
                "Questions",
                f"{record.tests if record.tests is not None else 'n/a'}",
                question_breakdown(record),
            ),
            ui.fact("Test set", escape(dataset.get("fingerprint", "not recorded"))),
            ui.fact(
                "Knowledge base",
                escape(f"{corpus.get('chunks')} chunks") if corpus else "not recorded",
                escape(corpus.get("collection", "")),
            ),
            ui.fact(
                "Models",
                escape(models.get("answer", "not recorded")),
                escape(", ".join(f"{k} {v}" for k, v in models.items())),
            ),
            ui.fact("Retrieval settings", escape(_settings_text(data.get("settings") or {}))),
        ]
    )
    rows = catalog.metric_rows(record.kind, record, None, all_metrics(record.kind))
    table_rows = "".join(
        f'<tr><td class="metric">{escape(row.name)}</td>'
        f'<td class="num">{ui.format_value(row.current, row.unit)}</td>'
        f'<td class="num ss-muted">{row.n_current if row.n_current is not None else "n/a"}</td></tr>'
        for row in rows
    )
    table = (
        '<div class="ss-table-wrap"><table class="ss-table"><thead><tr><th>Metric</th>'
        '<th class="num">Value</th><th class="num">n</th></tr></thead>'
        f"<tbody>{table_rows}</tbody></table></div>"
    )
    return ui.wrap(head + status + facts + ui.section_title("Summary") + table)


def categories_frame(record: catalog.RunRecord) -> pd.DataFrame:
    categories = record.data.get("categories") or {}
    metrics = CATEGORY_METRICS.get(record.kind or "", [])
    rows = []
    for name, summary in sorted(categories.items()):
        if not isinstance(summary, dict):
            continue
        row = {"category": name, "questions": summary.get("tests")}
        if record.kind == "answers":
            row["errors"] = summary.get("errors")
        for metric in metrics:
            value = summary.get(metric)
            if record.kind == "answers" and metric != "pass_rate" and not summary.get("graded"):
                value = None  # nothing graded: no measurement, not zero
            digits = 1 if catalog.METRIC_UNITS.get(metric) == "percent" else 3
            row[METRIC_NAMES.get(metric, metric)] = ui.round_value(value, digits)
        rows.append(row)
    return pd.DataFrame(rows)


def questions_frame(record: catalog.RunRecord, which: str = "all") -> pd.DataFrame:
    rows = catalog.question_rows(record.data)
    if which != "all":
        rows = [row for row in rows if row["status"] == which]
    order = {catalog.ERROR: 0, catalog.FAIL: 1, catalog.PASS: 2}
    rows.sort(key=lambda row: (order.get(row["status"], 3), row["category"]))
    frame = pd.DataFrame(rows)
    return frame.map(ui.round_value) if not frame.empty else frame


def comparison_html(result: catalog.PairComparison, before, after) -> str:
    base = result.base
    head = (
        '<div class="ss-header">'
        f"<h2>{escape(after.label or after.name)} vs {escape(before.label or before.name)}</h2>"
        f'<span class="ss-sub">{escape(after.kind or "")} · {result.shared} questions in both runs</span></div>'
    )
    notes = "".join(ui.note("Not like for like: " + escape(w), "warn") for w in base.warnings)
    if base.setting_changes:
        notes += ui.note("Settings changed: " + escape("; ".join(base.setting_changes)))
    rows = catalog.metric_rows(after.kind, after, before, all_metrics(after.kind))
    table = ui.metric_table(rows, after.label or after.name, before.label or before.name)
    moved = [
        (category, delta)
        for category, delta in base.categories
        if delta.verdict in ("better", "worse")
    ]
    moved_html = ""
    if moved:
        items = "".join(
            f"<li>{escape(category)} · {escape(METRIC_NAMES.get(d.metric, d.metric))}: "
            f"{ui.format_value(d.baseline, catalog.METRIC_UNITS.get(d.metric, ''))} → "
            f"{ui.format_value(d.run, catalog.METRIC_UNITS.get(d.metric, ''))} {ui.verdict_chip(d.verdict)}</li>"
            for category, d in moved
        )
        moved_html = (
            ui.section_title(
                "Categories that moved beyond noise", "small categories: confirm with a second run"
            )
            + f"<ul>{items}</ul>"
        )
    counts = ui.facts(
        [
            ui.fact("Newly failing", str(len(result.newly_failing)), "passed before, fail now"),
            ui.fact("Newly passing", str(len(result.newly_passing)), "failed before, pass now"),
            ui.fact("Errored (not graded)", str(len(result.errored)), "in the later run"),
            ui.fact(
                "Recovered from error", str(len(result.recovered)), "errored in the earlier run"
            ),
            ui.fact(
                "In one run only",
                str(len(result.only_before) + len(result.only_after)),
                f"{len(result.only_before)} earlier · {len(result.only_after)} later",
            ),
        ]
    )
    flip = (
        '<p class="ss-muted" style="font-size:12.5px">About 3 retrieval and 11 answer outcomes '
        "flip between two identical runs; trust a single question's change only if it repeats.</p>"
    )
    return ui.wrap(
        head + notes + table + moved_html + ui.section_title("Questions") + counts + flip
    )


def question_changes_frame(result: catalog.PairComparison) -> pd.DataFrame:
    rows = [
        {"change": "newly failing", "question": q, "detail": why} for q, why in result.newly_failing
    ]
    rows += [{"change": "newly passing", "question": q, "detail": ""} for q in result.newly_passing]
    rows += [
        {"change": "errored (not graded)", "question": q, "detail": e} for q, e in result.errored
    ]
    rows += [
        {"change": "recovered from error", "question": q, "detail": f"now {status}"}
        for q, status in result.recovered
    ]
    rows += [
        {"change": "only in earlier run", "question": q, "detail": ""} for q in result.only_before
    ]
    rows += [
        {"change": "only in later run", "question": q, "detail": ""} for q in result.only_after
    ]
    return pd.DataFrame(rows, columns=["change", "question", "detail"])


def _choices(records: list[catalog.RunRecord]) -> list[tuple[str, str]]:
    return [(record.display, record.name) for record in records]


def _baseline_choices(kind: str | None) -> list[tuple[str, str]]:
    choices = []
    for each in catalog.KINDS if kind in (None, "all") else (kind,):
        baseline = catalog.load_baseline(each)
        if baseline is not None:
            choices.append((f"accepted baseline · {each} ({baseline.label})", baseline.name))
    return choices


def find(name: str | None) -> catalog.RunRecord | None:
    if not name:
        return None
    if name.startswith("baseline:"):
        return catalog.load_baseline(name.split(":", 1)[1])
    return next((r for r in catalog.scan_runs() if r.name == name), None)


def build_runs_tab():
    """Build the tab inside the caller's gr.Tab; returns (loader, outputs)."""
    import gradio as gr

    gr.Markdown(
        "Every saved evaluation run. **Incomplete** runs (some questions errored, so they were "
        "never graded) and **archived** runs are hidden by default - tick them to see them. "
        "No run file is ever changed here."
    )
    with gr.Row():
        kind = gr.Radio(["all", "retrieval", "answers"], value="all", label="Kind")
        statuses = gr.CheckboxGroup(
            list(catalog.STATUSES), value=[catalog.COMPLETE], label="Status"
        )
    gr.Markdown("**Saved runs** (newest first)")
    table = gr.HTML()

    with gr.Tab("Open a run"):
        run = gr.Dropdown(label="Run", choices=[], filterable=True)
        details = gr.HTML()
        categories = gr.Dataframe(label="By category", interactive=False, wrap=True)
        which = gr.Radio(QUESTION_FILTERS, value="all", label="Questions")
        questions = gr.Dataframe(
            label="Per question (errors first)", wrap=True, max_height=520, interactive=False
        )

    with gr.Tab("Compare two runs"):
        gr.Markdown(
            "Pick two runs **of the same kind**. Differences inside the noise band are reported "
            "as within noise. Errored questions are listed separately, never as regressions."
        )
        with gr.Row():
            before = gr.Dropdown(label="Earlier / reference run (A)", choices=[], filterable=True)
            after = gr.Dropdown(label="Later run (B)", choices=[], filterable=True)
            compare = gr.Button("Compare", variant="primary", scale=0)
        comparison = gr.HTML()
        changes = gr.Dataframe(
            label="Questions that changed", wrap=True, max_height=480, interactive=False
        )

    def listing(kind_value, status_values):
        records = catalog.scan_runs()
        shown = catalog.filter_runs(records, kind_value, tuple(status_values or ()))
        return shown, records

    def refresh(kind_value, status_values, current_run, current_before, current_after):
        shown, records = listing(kind_value, status_values)
        run_choices = _choices(shown)
        names = [name for _, name in run_choices]
        compare_choices = _baseline_choices(kind_value) + run_choices
        compare_names = [name for _, name in compare_choices]
        # Defaults: the accepted baseline vs the default reference run (complete only).
        default_kind = kind_value if kind_value in catalog.KINDS else "retrieval"
        baseline = catalog.load_baseline(default_kind)
        reference = catalog.default_reference(records, default_kind, baseline)
        default_before = baseline.name if baseline and baseline.name in compare_names else None
        default_after = reference.name if reference and reference.name in compare_names else None
        return (
            runs_table_html(shown),
            gr.update(
                choices=run_choices,
                value=current_run if current_run in names else (names[0] if names else None),
            ),
            gr.update(
                choices=compare_choices,
                value=current_before if current_before in compare_names else default_before,
            ),
            gr.update(
                choices=compare_choices,
                value=current_after if current_after in compare_names else default_after,
            ),
        )

    def open_run(name, which_value):
        record = find(name)
        if record is None:
            return "", pd.DataFrame(), pd.DataFrame()
        if record.status == catalog.UNREADABLE:
            return run_details_html(record), pd.DataFrame(), pd.DataFrame()
        return (
            run_details_html(record),
            categories_frame(record),
            questions_frame(record, which_value),
        )

    def filter_questions(name, which_value):
        record = find(name)
        if record is None or record.status == catalog.UNREADABLE:
            return pd.DataFrame()
        return questions_frame(record, which_value)

    def run_comparison(before_name, after_name):
        first, second = find(before_name), find(after_name)
        if first is None or second is None:
            return ui.wrap(ui.note("Choose two runs to compare.", "warn")), pd.DataFrame()
        try:
            result = catalog.compare_records(first, second)
        except catalog.IncompatibleRuns as error:
            return ui.wrap(ui.note(escape(str(error)), "bad")), pd.DataFrame()
        return comparison_html(result, first, second), question_changes_frame(result)

    filters = [kind, statuses]
    selections = [run, before, after]
    for control in filters:
        control.input(refresh, [*filters, *selections], [table, *selections])
    run.change(open_run, [run, which], [details, categories, questions])
    which.input(filter_questions, [run, which], questions)
    compare.click(run_comparison, [before, after], [comparison, changes])

    def load():
        return refresh("all", [catalog.COMPLETE], None, None, None)

    # The dashboard runs the default comparison (baseline vs reference) after loading.
    return load, [table, *selections], (run_comparison, [before, after], [comparison, changes])
