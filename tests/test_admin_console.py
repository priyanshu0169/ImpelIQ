"""
Offline tests for the admin console redesign: the pipeline summary, the Overview's
status / headline / attention / activity blocks, the evaluation confirmation gate and
the playground's evidence panels. Pure functions only - no store, no gateway.
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pytest

from shopsage.evaluation import run_catalog as catalog
from shopsage.rag.assistant import TurnResult
from shopsage.settings import PROJECT_ROOT
from shopsage.site_profile import load_site_profile
from shopsage.ui import components as ui
from shopsage.ui import dashboard, overview, quality
from shopsage.ui.knowledge import Corpus, DocumentInfo

PROFILE = load_site_profile(PROJECT_ROOT / "config" / "site-profile.json")  # read-only
DEFAULTS = PROFILE.retrieval


def _record(name, status=catalog.COMPLETE, kind="answers", created="2026-11-12T15:53:17", **kw):
    data = kw.pop("data", {"summary": {"tests": 10}, "results": []})
    return catalog.RunRecord(
        name=name,
        path=Path(name),
        status=status,
        kind=kind,
        created_at=created,
        tests=kw.pop("tests", 10),
        data=data,
        **kw,
    )


def _corpus(statuses=("ok", "ok", "untrusted", "not_extracted")):
    docs = {
        f"d{i}": DocumentInfo(
            document_id=f"d{i}",
            title=f"Doc {i}",
            url=f"https://example.com/{i}",
            content_type="blog",
            section=None,
            published_date="2026-01-01" if status == "ok" else None,
            published_date_status=status,
            event_start_date=None,
            webinar_session_date=None,
            chunks=[{"text": "x"}],
        )
        for i, status in enumerate(statuses)
    }
    return Corpus(documents=docs, chunks=len(docs))


def _defaults_values():
    return [
        *(getattr(DEFAULTS, field) for _, field in dashboard.PIPELINE_FLAGS),
        DEFAULTS.top_k,
        DEFAULTS.min_score,
        DEFAULTS.min_rerank_score,
    ]


# --- Pipeline summary -------------------------------------------------------------------------


def test_pipeline_summary_shows_profile_defaults():
    html = dashboard.pipeline_summary_html(DEFAULTS, *_defaults_values())
    assert "site profile defaults" in html
    assert "differ from the site profile" not in html
    assert f"top k {DEFAULTS.top_k}" in html


def test_pipeline_summary_marks_every_change():
    values = _defaults_values()
    values[0] = not values[0]  # query rewriting flipped
    values[-3] = DEFAULTS.top_k + 1
    html = dashboard.pipeline_summary_html(DEFAULTS, *values)
    assert "2 setting(s) differ from the site profile" in html
    assert f"top k {DEFAULTS.top_k + 1} *" in html


# --- Evaluation confirmation gate ------------------------------------------------------------------


def test_evaluation_runs_need_an_explicit_confirmation():
    with pytest.raises(gr.Error):
        dashboard._require_confirmation(False)
    dashboard._require_confirmation(True)  # no error


# --- Playground panels -------------------------------------------------------------------------


def test_playground_panels_explain_small_talk():
    result = TurnResult()
    assert "small talk" in dashboard._format_plan(result)
    assert "No knowledge-base content" in dashboard._format_context(result)


# --- Overview blocks ---------------------------------------------------------------------------


def test_status_never_claims_the_gateway_was_checked():
    html = overview.status_html(
        [("Qdrant", "ok", "1 ms"), ("Knowledge collection", "bad", "x")], "12:00:00"
    )
    # Plain-language health: healthy / degraded / unavailable / not checked. The gateway is
    # never probed, so it is never shown as healthy.
    assert 'aria-label="AI gateway: not checked"' in html
    assert "AI gateway: healthy" not in html
    assert 'aria-label="Qdrant: healthy"' in html
    assert 'aria-label="Knowledge collection: unavailable"' in html
    assert "cannot answer questions right now" in html  # overall status follows the collection
    assert "ss-pill" in ui.status_pill("AI gateway", "") and "not checked" in ui.status_pill(
        "AI gateway", ""
    )


def test_key_metrics_name_their_source_run_and_never_invent_values():
    answers = _record(
        "20261112-155317-answers.json",
        label="offerings-v1",
        data={"summary": {"pass_rate": 93.8, "tests": 96}, "results": []},
    )
    html = overview.key_metrics_html(_corpus(), None, answers)
    assert "93.8% passed" in html and "offerings-v1 · 2026-11-12 15:53" in html
    assert "Not available" in html  # retrieval side missing -> Not available, never 0
    assert "historical, not live traffic" in html
    assert "Documents indexed" in html and "Searchable passages" in html


def test_key_metrics_disclose_different_runs_and_test_sets():
    retrieval = _record("r.json", kind="retrieval", label="r", fingerprint="aaa")
    answers = _record("a.json", label="a", fingerprint="bbb")
    html = overview.key_metrics_html(_corpus(), retrieval, answers)
    assert "two different saved runs" in html and "different test sets" in html
    same = _record("a2.json", label="a2", fingerprint="aaa")
    assert "on the same test set" in overview.key_metrics_html(_corpus(), retrieval, same)


def test_overview_never_shows_filesystem_paths():
    assert not hasattr(overview, "header_html")  # the old header printed the store path
    assert not hasattr(overview, "short_location")


def test_attention_flags_incomplete_newest_run_dates_and_missing_traces():
    records = [
        _record("old.json", created="2026-11-10T10:00:00"),
        _record(
            "new.json",
            status=catalog.INCOMPLETE,
            reason="3 of 10 questions errored",
            created="2026-11-12T10:00:00",
        ),
    ]
    items = overview.attention_items(
        records, _corpus(), traced=set(), reference_chunks={"answers": 99}
    )
    titles = [item["title"] for item in items]
    assert titles[0] == "The most recent evaluation run is incomplete"
    assert "3 of 10 questions errored" in items[0]["detail"]
    assert "Publication dates need review" in titles
    assert any("different knowledge base" in t for t in titles)
    assert "No saved run has retrieval or answer traces yet" in titles


def test_attention_is_quiet_when_everything_is_fine():
    records = [_record("a.json")]
    items = overview.attention_items(
        records, _corpus(("ok",)), traced={"a.json"}, reference_chunks={"answers": 1}
    )
    assert items == []
    assert "Nothing needs attention" in overview.attention_html(items)


def test_attention_escapes_run_text():
    records = [_record("x.json", status=catalog.INCOMPLETE, reason="<script>alert(1)</script>")]
    html = overview.attention_html(overview.attention_items(records, None, set()))
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_recent_runs_newest_first_and_escaped():
    records = [
        _record("a.json", label="first", created="2026-11-01T00:00:00"),
        _record("b.json", label="<b>second</b>", created="2026-11-02T00:00:00"),
    ]
    html = overview.recent_runs_html(records, limit=1)
    assert html.index("second") < html.index("first")
    assert "Show 1 more" in html  # only the latest are open by default
    assert "<b>second</b>" not in html
    assert "No evaluation run" in overview.recent_runs_html([])


def test_empty_state_and_page_head_escape_titles():
    assert "&lt;x&gt;" in ui.empty_state("<x>")
    assert "&lt;y&gt;" in ui.page_head("<y>")


def test_theme_builds_and_css_defines_both_palettes():
    assert dashboard.THEME is not None
    for name, (light, dark) in ui.PALETTE.items():
        token = f"--ss-{name.replace('_', '-')}"
        assert f"{token}:{light}" in ui.DASHBOARD_CSS and f"{token}:{dark}" in ui.DASHBOARD_CSS


# --- Quality scorecard ---------------------------------------------------------------------------


def _row(question, unanswerable=False, **result):
    return {
        "test": {"question": question, "category": "c", "unanswerable": unanswerable},
        "result": result,
    }


def test_scorecard_reads_saved_values_and_marks_missing_metrics():
    retrieval = _record(
        "r.json",
        kind="retrieval",
        label="final",
        data={
            "summary": {"tests": 3, "pass_rate": 66.7, "url_hit_rate": 100.0, "mrr": 0.85},
            "settings": {"top_k": 8},
            "results": [
                _row("q1", passed=True),
                _row("q2", passed=False, reason="missing keyword"),
            ],
        },
    )
    html = quality.scorecard_html(retrieval, None)
    assert "100.0%" in html and "0.850" in html
    assert "K = 8" in html
    assert html.count("Not available") >= 2  # Recall@K and Precision@K are never invented
    assert "missing keyword" in html  # failed questions are listed for drill-down
    assert "Example (illustrative only, not a ShopSage result)" in html


def test_scorecard_discloses_two_runs():
    r = _record("r.json", kind="retrieval", fingerprint="x")
    a = _record("a.json", fingerprint="x")
    assert "two different saved runs" in quality.scorecard_html(r, a)


def test_refusal_matrix_counts_saved_fields_only():
    answers = _record(
        "a.json",
        data={
            "summary": {},
            "results": [
                _row("u1", True, outcome="no_answer", passed=True),
                _row("u2", True, outcome="grounded", passed=True),
                _row("a1", False, outcome="no_answer", passed=False),
                _row("a2", False, outcome="grounded", passed=True),
                _row("a3", False, error="TimeoutError", passed=False),
            ],
        },
    )
    counts = quality.refusal_matrix(answers)
    assert counts == {
        "correct_refusal": 1,
        "incorrect_refusal": 1,
        "answered_answerable": 1,
        "answered_unanswerable": 1,
        "answered_unanswerable_passed": 1,
        "errored": 1,
    }
    retrieval = _record(
        "r.json", kind="retrieval", data={"summary": {}, "results": [_row("u", True, refused=True)]}
    )
    assert quality.refusal_matrix(retrieval)["correct_refusal"] == 1


def test_every_metric_explains_itself_and_keyword_metrics_are_not_called_page_metrics():
    names = {m.name: m for m in quality.METRICS}
    assert names["Keyword MRR"].key == "mrr" and names["MRR (pages)"].key == "url_mrr"
    assert names["Recall@K"].key is None and names["Precision@K"].key is None
    for metric in quality.METRICS:
        assert metric.short and metric.reading and metric.how
    assert "not claim-level" in names["Citation hit rate"].how
    assert "Methodology" in quality.methodology_html()
