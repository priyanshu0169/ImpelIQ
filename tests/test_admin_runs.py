"""
Offline tests for the dashboard's run catalogue, Overview metrics and Runs & comparison
tab: loading and classifying saved runs, opening one, comparing two, keeping incomplete
runs out of the defaults, missing metrics, malformed files - and that none of it ever
changes a run file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from shopsage.evaluation import run_catalog as catalog
from shopsage.evaluation.evaluator import RESULTS_DIR
from shopsage.ui import components as ui
from shopsage.ui import overview, runs_tab

FINGERPRINT = "abc123def456"


# --- Builders for saved-run files ----------------------------------------------------------


def retrieval_row(question, passed, category="services", url_mrr=1.0, unanswerable=False):
    return {
        "test": {
            "question": question,
            "keywords": [],
            "reference_answer": "",
            "category": category,
            "expected_urls": [] if unanswerable else ["/page"],
            "unanswerable": unanswerable,
        },
        "result": {
            "mrr": None,
            "ndcg": None,
            "keyword_coverage": None,
            "url_mrr": None if unanswerable else url_mrr,
            "url_ndcg": None if unanswerable else url_mrr,
            "url_hit": None if unanswerable else url_mrr > 0,
            "refused": unanswerable and passed,
            "passed": passed,
            "reason": "" if passed else "expected page not in top results",
            "search_queries": [question],
            "retrieved": [{"title": "Page", "url": "https://x.test/page", "rerank_score": 8.0}],
            "latency_ms": 1200,
        },
    }


def answer_row(question, status, category="services", accuracy=5.0):
    graded = status != "error"
    return {
        "test": {
            "question": question,
            "keywords": [],
            "reference_answer": "ref",
            "category": category,
            "expected_urls": ["/page"],
            "unanswerable": False,
        },
        "result": {
            "evaluation": {
                "feedback": "fine",
                "accuracy": accuracy,
                "completeness": 4.0,
                "relevance": 4.0,
                "groundedness": 5.0,
            }
            if graded
            else None,
            "answer": "An answer" if graded else "",
            "outcome": "grounded" if graded else "",
            "sources": ["https://x.test/page"] if graded else [],
            "citation_hit": True if graded else None,
            "passed": status == "pass",
            "reason": "" if status == "pass" else ("accuracy 2" if graded else "error: Budget"),
            "error": "" if graded else "OpenAIInvalidRequestError: Budget has been exceeded!",
            "latency_ms": 9000 if graded else 0,
        },
    }


def run_file(kind, rows, label="", summary=None, fingerprint=FINGERPRINT, **extra):
    data = {
        "kind": kind,
        "label": label,
        "created_at": "2026-11-12T12:00:00",
        "settings": {"top_k": 8, "reranking": True, "hybrid_search": True},
        "models": {"answer": "m", "utility": "m", "judge": "j", "embedding": "e"},
        "dataset": {"tests": len(rows), "fingerprint": fingerprint},
        "corpus": {"collection": "kb", "chunks": 100},
        "concurrency": {"parallel_questions": 4},
        "summary": summary or {},
        "categories": {},
        "results": rows,
    }
    data.update(extra)
    return data


def retrieval_summary(rows, p50=1200):
    passed = sum(1 for r in rows if r["result"]["passed"])
    summary = {
        "tests": len(rows),
        "pass_rate": 100.0 * passed / len(rows),
        "url_mrr": 0.8,
        "url_ndcg": 0.8,
        "url_hit_rate": 90.0,
        "refusal_accuracy": None,
        "avg_latency_ms": 1200,
    }
    if p50 is not None:
        summary.update({"p50_latency_ms": p50, "p90_latency_ms": p50 * 2})
    return summary


def answers_summary(rows):
    graded = [r for r in rows if r["result"]["evaluation"]]
    return {
        "tests": len(rows),
        "graded": len(graded),
        "errors": len(rows) - len(graded),
        "pass_rate": 100.0 * sum(1 for r in rows if r["result"]["passed"]) / len(rows),
        "accuracy": 4.5 if graded else None,
        "completeness": 4.0 if graded else None,
        "relevance": 4.0 if graded else None,
        "groundedness": 5.0 if graded else None,
        "citation_hit_rate": 100.0 if graded else None,
        "refusal_accuracy": None,
        "false_refusal_rate": 0.0 if graded else None,
        "avg_latency_ms": 9000 if graded else 0,
        "p50_latency_ms": 9000 if graded else 0,
        "p90_latency_ms": 9500 if graded else 0,
    }


def write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data, indent=2)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def run_dirs(tmp_path, monkeypatch):
    """A results folder like the real one: complete, incomplete, archived, broken runs."""
    results, baselines = tmp_path / "results", tmp_path / "baselines"
    questions = ["Q1", "Q2", "Q3", "Q4"]

    base_r = [retrieval_row(q, True) for q in questions[:3]] + [retrieval_row("Q4", False)]
    write(
        baselines / "retrieval.json",
        run_file("retrieval", base_r, "base", retrieval_summary(base_r)),
    )
    base_a = [answer_row(q, "pass") for q in questions[:3]] + [answer_row("Q4", "fail", accuracy=2)]
    write(baselines / "answers.json", run_file("answers", base_a, "base", answers_summary(base_a)))

    # Retrieval: Q1 now fails, Q4 now passes.
    new_r = [retrieval_row("Q1", False, url_mrr=0.0)] + [
        retrieval_row(q, True) for q in ("Q2", "Q3", "Q4")
    ]
    write(
        results / "20261101-100000-retrieval.json",
        run_file("retrieval", new_r, "good", retrieval_summary(new_r)),
    )
    # Answers: an older complete run, then a newer run where the gateway failed.
    good_a = [answer_row(q, "pass") for q in questions]
    write(
        results / "20261101-110000-answers.json",
        run_file("answers", good_a, "good", answers_summary(good_a)),
    )
    bad_a = [
        answer_row("Q1", "pass"),
        answer_row("Q2", "error"),
        answer_row("Q3", "error"),
        answer_row("Q4", "fail", accuracy=2),
    ]
    write(
        results / "20261102-120000-answers.json",
        run_file("answers", bad_a, "final-validation", answers_summary(bad_a)),
    )
    # A run on another test set, an old run with no fingerprint and no latency.
    other = [retrieval_row("Other", True)]
    write(
        results / "20261103-090000-retrieval.json",
        run_file("retrieval", other, "products", retrieval_summary(other), fingerprint="ffff"),
    )
    old = [retrieval_row(q, True) for q in questions]
    legacy = run_file("retrieval", old, "", retrieval_summary(old, p50=None))
    for key in ("dataset", "corpus", "models", "concurrency"):
        legacy.pop(key)
    write(results / "20261020-090000-retrieval.json", legacy)
    # Archived, malformed, not-a-run.
    write(
        results / "discarded" / "20261021-090000-answers.json",
        run_file("answers", good_a, "old", answers_summary(good_a)),
    )
    write(results / "20261022-090000-retrieval.json", "{ this is not json")
    write(results / "20261023-090000-answers.json", [1, 2, 3])

    monkeypatch.setattr(catalog, "RESULTS_DIR", results)
    monkeypatch.setattr(catalog, "BASELINE_DIR", baselines)
    return results, baselines


def fingerprints(folder: Path) -> dict[str, tuple[str, int]]:
    """sha256 and mtime of every file under a folder."""
    return {
        str(path.relative_to(folder)): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def by_name(records):
    return {record.name: record for record in records}


# --- Loading and classification -----------------------------------------------------------


def test_saved_runs_are_loaded_and_classified(run_dirs):
    records = by_name(catalog.scan_runs())
    status = {name: record.status for name, record in records.items()}
    assert status == {
        "20261103-090000-retrieval.json": "complete",
        "20261102-120000-answers.json": "incomplete",
        "20261101-110000-answers.json": "complete",
        "20261101-100000-retrieval.json": "complete",
        "20261023-090000-answers.json": "unreadable",
        "20261022-090000-retrieval.json": "unreadable",
        "20261020-090000-retrieval.json": "complete",
        "discarded/20261021-090000-answers.json": "archived",
    }
    # Newest first, by the timestamp in the file name.
    assert list(records)[0] == "20261103-090000-retrieval.json"
    assert "invalid JSON" in records["20261022-090000-retrieval.json"].reason
    assert records["20261102-120000-answers.json"].errors == 2


def test_incomplete_classification_rules():
    rows = [answer_row("Q1", "pass"), answer_row("Q2", "error")]
    assert (
        catalog.classify(run_file("answers", rows, summary=answers_summary(rows)))[0]
        == "incomplete"
    )
    # Fewer results than the summary says were run is incomplete too.
    short = run_file("retrieval", [retrieval_row("Q1", True)], summary={"tests": 5})
    assert catalog.classify(short) == ("incomplete", "only 1 of 5 questions have results")
    complete = [answer_row("Q1", "pass")]
    assert (
        catalog.classify(run_file("answers", complete, summary=answers_summary(complete)))[0]
        == "complete"
    )
    assert catalog.classify({"kind": "answers", "summary": {}})[0] == "unreadable"  # no results
    assert catalog.classify({"kind": "other", "summary": {}, "results": []})[0] == "unreadable"
    assert (
        catalog.classify(run_file("answers", complete, summary={}), archived=True)[0] == "archived"
    )


def test_empty_and_missing_results_folder(tmp_path):
    assert catalog.scan_runs(tmp_path / "does-not-exist") == []
    (tmp_path / "empty").mkdir()
    assert catalog.scan_runs(tmp_path / "empty") == []
    assert catalog.load_baseline("retrieval", tmp_path / "empty") is None


def test_unreadable_baseline_is_ignored(tmp_path):
    write(tmp_path / "retrieval.json", "{broken")
    assert catalog.load_baseline("retrieval", tmp_path) is None


# --- Default KPIs leave incomplete runs out ----------------------------------------------------


def test_incomplete_run_is_excluded_from_default_reference(run_dirs):
    records = catalog.scan_runs()
    answers_baseline = catalog.load_baseline("answers")
    chosen = catalog.default_reference(records, "answers", answers_baseline)
    # The newer run errored, so the older complete run is the reference.
    assert chosen.name == "20261101-110000-answers.json"
    retrieval_baseline = catalog.load_baseline("retrieval")
    chosen = catalog.default_reference(records, "retrieval", retrieval_baseline)
    # Same test set as the baseline: the newer run on another test set is skipped.
    assert chosen.name == "20261101-100000-retrieval.json"
    # Without a baseline: the newest complete run of the kind.
    assert catalog.default_reference(records, "retrieval").name == "20261103-090000-retrieval.json"
    # Incomplete runs are not even offered by the default (complete-only) filter.
    offered = {r.name for r in catalog.filter_runs(records, "answers")}
    assert "20261102-120000-answers.json" not in offered
    assert "20261102-120000-answers.json" in {
        r.name for r in catalog.filter_runs(records, "answers", ("incomplete",))
    }


def test_overview_section_uses_complete_reference_with_sizes(run_dirs):
    records = catalog.scan_runs()
    baseline = catalog.load_baseline("answers")
    current = catalog.default_reference(records, "answers", baseline)
    html = overview.kind_section("answers", current, baseline, live_chunks=100)
    assert "good" in html and "final-validation" not in html
    rows = catalog.metric_rows("answers", current, baseline)
    accuracy = next(row for row in rows if row.metric == "accuracy")
    assert accuracy.n_current == 4 and accuracy.n_reference == 4
    assert accuracy.verdict in {"better", "worse", "~ same"}
    # The store changed since the run: the overview says so.
    assert "store now holds" in overview.kind_section("answers", current, baseline, live_chunks=250)


def test_overview_with_no_complete_run(tmp_path):
    html = overview.kind_section("answers", None, None)
    assert "No complete answers run" in html


def test_real_final_validation_answer_run_is_incomplete_and_not_default():
    """The real repository run with 31 gateway errors (skipped if the file is absent)."""
    path = RESULTS_DIR / "20261112-174728-answers.json"
    if not path.exists():
        pytest.skip("historical run not present in this checkout")
    before = fingerprints(RESULTS_DIR)
    records = catalog.scan_runs(RESULTS_DIR)
    record = by_name(records)["20261112-174728-answers.json"]
    assert record.status == "incomplete" and record.errors == 31
    baseline = catalog.load_baseline("answers")
    reference = catalog.default_reference(records, "answers", baseline)
    assert reference is not None and reference.name != record.name
    assert reference.status == "complete"
    assert fingerprints(RESULTS_DIR) == before  # reading never changes a run file


# --- Missing metrics ----------------------------------------------------------------------------


def test_missing_metrics_stay_missing(run_dirs):
    records = by_name(catalog.scan_runs())
    legacy = records["20261020-090000-retrieval.json"]
    assert catalog.metric_value(legacy.data, "p50_latency_ms") is None  # never recorded
    rows = catalog.metric_rows("retrieval", legacy, catalog.load_baseline("retrieval"))
    p50 = next(row for row in rows if row.metric == "p50_latency_ms")
    assert p50.current is None and p50.difference is None and p50.verdict == "n/a"
    assert ui.format_value(None, "ms") == "n/a"
    assert "n/a" in ui.metric_table(rows, "run", "baseline")

    # An answers run where nothing was graded: latency 0 and scores None are not measurements.
    errored = [answer_row("Q1", "error")]
    data = run_file("answers", errored, summary=answers_summary(errored))
    assert catalog.metric_value(data, "p50_latency_ms") is None
    assert catalog.metric_value(data, "accuracy") is None
    assert catalog.metric_value(data, "pass_rate") == 0.0  # a real (if bad) number
    assert catalog.graded_pass_rate(data) is None


def test_formatting():
    assert ui.format_value(93.75, "percent") == "93.8%"
    assert ui.format_value(4.5625, "score") == "4.56 / 5"
    assert ui.format_value(22290, "ms") == "22.3 s"
    assert ui.format_value(0.90019, "ratio") == "0.900"
    assert ui.format_difference(6.25, "percent") == "+6.2 pts"
    assert ui.format_difference(-0.1, "score") == "−0.100"
    assert ui.format_difference(None, "score") == "n/a"


# --- Opening a run ------------------------------------------------------------------------------


def test_open_past_run_shows_questions_with_errors_apart(run_dirs):
    record = by_name(catalog.scan_runs())["20261102-120000-answers.json"]
    rows = catalog.question_rows(record.data)
    assert [row["status"] for row in rows] == ["pass", "error", "error", "fail"]
    error_row = rows[1]
    assert error_row["why it failed"] == "" and "Budget" in error_row["error"]
    html = runs_tab.run_details_html(record)
    assert "Incomplete run" in html and "50.0%" in html  # 1 of 2 graded questions passed
    assert list(runs_tab.questions_frame(record, "error")["status"]) == ["error", "error"]
    assert list(runs_tab.questions_frame(record)["status"])[:2] == ["error", "error"]
    frame = runs_tab.runs_frame([record])
    assert frame.loc[0, "status"] == "incomplete" and frame.loc[0, "errors"] == 2
    assert frame.loc[0, "pass rate excl. errors %"] == 50.0


def test_runs_list_shows_status_and_reason(run_dirs):
    records = catalog.scan_runs()
    html = runs_tab.runs_table_html(catalog.filter_runs(records, "answers", ("incomplete",)))
    assert (
        "final-validation" in html and "incomplete" in html and "2 of 4 questions errored" in html
    )
    assert "No saved run matches" in runs_tab.runs_table_html([])


def test_open_unreadable_run_explains_why(run_dirs):
    record = by_name(catalog.scan_runs())["20261022-090000-retrieval.json"]
    assert "invalid JSON" in runs_tab.run_details_html(record)
    frame = runs_tab.runs_frame([record])
    assert frame.loc[0, "status"] == "unreadable"


def test_categories_without_graded_answers_are_not_zero():
    record = catalog.RunRecord(
        name="x",
        path=Path("x"),
        status="incomplete",
        kind="answers",
        data={
            "categories": {
                "blogs": {"tests": 2, "graded": 0, "errors": 2, "pass_rate": 0.0, "accuracy": 0}
            }
        },
    )
    frame = runs_tab.categories_frame(record)
    assert frame.loc[0, "Accuracy"] is None and frame.loc[0, "Pass rate"] == 0.0


# --- Comparing two runs --------------------------------------------------------------------------


def test_compare_two_selected_runs(run_dirs):
    records = by_name(catalog.scan_runs())
    before = catalog.load_baseline("retrieval")
    after = records["20261101-100000-retrieval.json"]
    result = catalog.compare_records(before, after)
    assert result.newly_failing == [("Q1", "expected page not in top results")]
    assert result.newly_passing == ["Q4"]
    assert result.errored == [] and result.shared == 4
    html = runs_tab.comparison_html(result, before, after)
    assert "Page MRR" in html and "Newly failing" in html


def test_comparison_keeps_errors_apart_from_failures(run_dirs):
    records = by_name(catalog.scan_runs())
    before = records["20261101-110000-answers.json"]
    after = records["20261102-120000-answers.json"]
    result = catalog.compare_records(before, after)
    assert sorted(q for q, _ in result.errored) == ["Q2", "Q3"]
    assert [q for q, _ in result.newly_failing] == ["Q4"]  # a graded failure
    assert any("incomplete" in warning for warning in result.base.warnings)
    changes = runs_tab.question_changes_frame(result)
    assert set(changes["change"]) == {"errored (not graded)", "newly failing"}
    # And back: questions that errored earlier are "recovered", not "newly passing".
    reverse = catalog.compare_records(after, before)
    assert sorted(q for q, _ in reverse.recovered) == ["Q2", "Q3"]
    assert reverse.newly_passing == ["Q4"]


def test_like_for_like_warnings(run_dirs):
    records = by_name(catalog.scan_runs())
    result = catalog.compare_records(
        records["20261101-100000-retrieval.json"], records["20261103-090000-retrieval.json"]
    )
    assert any("test set differs" in warning for warning in result.base.warnings)
    assert result.only_before and result.only_after == ["Other"]
    legacy = catalog.compare_records(
        records["20261020-090000-retrieval.json"], records["20261101-100000-retrieval.json"]
    )
    assert any("not recorded" in warning for warning in legacy.base.warnings)


def test_incompatible_runs_are_refused(run_dirs):
    records = by_name(catalog.scan_runs())
    with pytest.raises(catalog.IncompatibleRuns, match="cannot compare"):
        catalog.compare_records(
            records["20261101-100000-retrieval.json"], records["20261101-110000-answers.json"]
        )
    with pytest.raises(catalog.IncompatibleRuns, match="unreadable"):
        catalog.compare_records(
            records["20261022-090000-retrieval.json"], records["20261101-100000-retrieval.json"]
        )


# --- Historical files are never changed ------------------------------------------------------------


def test_reading_opening_and_comparing_never_changes_run_files(run_dirs):
    results, baselines = run_dirs
    before = fingerprints(results), fingerprints(baselines)
    records = catalog.scan_runs()
    for record in records:
        runs_tab.run_details_html(record)
        if record.status != "unreadable":
            runs_tab.questions_frame(record)
            runs_tab.categories_frame(record)
    named = by_name(records)
    catalog.compare_records(
        named["20261101-110000-answers.json"], named["20261102-120000-answers.json"]
    )
    catalog.compare_records(
        catalog.load_baseline("retrieval"), named["20261101-100000-retrieval.json"]
    )
    overview.kind_section(
        "answers", named["20261101-110000-answers.json"], catalog.load_baseline("answers")
    )
    runs_tab.runs_frame(records)
    # Same files (none added, none removed), same bytes, same modification times.
    assert (fingerprints(results), fingerprints(baselines)) == before
