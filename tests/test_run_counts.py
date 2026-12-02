"""
Regression tests for the run catalogue's question counts: total, completed, passed, failed,
missing and evaluation errors are kept apart and every consumer uses the same numbers.
Offline: synthetic run files in a temporary folder; nothing in evaluation/ is read or changed.
"""

from __future__ import annotations

import json

from shopsage.evaluation import run_catalog as catalog
from shopsage.ui import quality, runs_tab
from shopsage.ui.overview import recent_runs_html


def _answers_row(
    question, passed=True, error=None, graded=True, unanswerable=False, outcome="grounded"
):
    evaluation = (
        {"accuracy": 5, "completeness": 5, "relevance": 5, "groundedness": 5, "feedback": ""}
        if graded and not error
        else None
    )
    return {
        "test": {"question": question, "category": "c", "unanswerable": unanswerable},
        "result": {
            "evaluation": evaluation,
            "answer": "",
            "outcome": outcome,
            "passed": passed and not error and graded,
            "reason": "" if passed else "accuracy 2",
            "error": error,
        },
    }


def _retrieval_row(question, passed=True):
    return {
        "test": {"question": question, "category": "c", "unanswerable": False},
        "result": {
            "passed": passed,
            "refused": False,
            "reason": "" if passed else "missing keyword",
        },
    }


def _write(tmp_path, name, kind, rows, tests=None, errors=None):
    summary = {"tests": len(rows) if tests is None else tests, "pass_rate": 0.0}
    if kind == "answers":
        summary["errors"] = (
            errors
            if errors is not None
            else sum(1 for r in rows if r["result"]["evaluation"] is None)
        )
    path = tmp_path / name
    data = {
        "kind": kind,
        "label": name,
        "created_at": "2026-11-20T10:00:00",
        "summary": summary,
        "results": rows,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return catalog.read_run(path)


def test_complete_run(tmp_path):
    record = _write(tmp_path, "a.json", "answers", [_answers_row("q1"), _answers_row("q2")])
    assert record.status == catalog.COMPLETE
    assert record.counts == catalog.QuestionCounts(
        total=2, with_results=2, missing=0, errors=0, completed=2, passed=2, failed=0
    )
    assert record.errors == 0


def test_failed_questions_are_not_errors(tmp_path):
    rows = [_answers_row("q1"), _answers_row("q2", passed=False), _answers_row("q3", passed=False)]
    record = _write(tmp_path, "f.json", "answers", rows)
    assert record.status == catalog.COMPLETE  # failures do not make a run incomplete
    assert (record.counts.failed, record.counts.errors, record.counts.passed) == (2, 0, 1)


def test_incomplete_run_with_errors(tmp_path):
    rows = [_answers_row("q1"), _answers_row("q2", error="RateLimitError: budget exceeded")]
    record = _write(tmp_path, "e.json", "answers", rows)
    assert record.status == catalog.INCOMPLETE
    assert (record.counts.errors, record.counts.completed, record.counts.failed) == (1, 1, 0)
    assert record.errors == 1


def test_ungraded_row_without_error_text_is_an_error(tmp_path):
    rows = [_answers_row("q1"), _answers_row("q2", graded=False)]
    record = _write(tmp_path, "u.json", "answers", rows)
    assert record.counts.errors == 1 and record.status == catalog.INCOMPLETE
    assert catalog.question_status(rows[1]["result"]) == catalog.ERROR


def test_missing_rows_are_counted_apart(tmp_path):
    record = _write(tmp_path, "m.json", "retrieval", [_retrieval_row("q1")], tests=3)
    assert record.status == catalog.INCOMPLETE
    assert (record.counts.total, record.counts.missing, record.counts.errors) == (3, 2, 0)


def test_mixed_run_keeps_every_count_separate(tmp_path):
    rows = [
        _answers_row("p1"),
        _answers_row("p2"),
        _answers_row("f1", passed=False),
        _answers_row("e1", error="TimeoutError"),
        _answers_row("e2", graded=False),
    ]
    record = _write(tmp_path, "x.json", "answers", rows, tests=6)
    counts = record.counts
    assert counts == catalog.QuestionCounts(
        total=6, with_results=5, missing=1, errors=2, completed=3, passed=2, failed=1
    )
    # Every consumer shows the same numbers.
    assert (
        runs_tab.question_breakdown(record) == "2 passed · 1 failed · 2 errors · 1 without results"
    )
    frame = runs_tab.runs_frame([record])
    assert frame.loc[0, "failed"] == 1 and frame.loc[0, "errors"] == 2
    table = runs_tab.runs_table_html([record])
    assert '<th class="num">Failed</th>' in table and '<th class="num">Errors</th>' in table
    assert "2 passed · 1 failed · 2 errors" in recent_runs_html([record])
    verdict = quality.verdict_html(record, "answers")
    assert "1 failed" in verdict and "2 errors (not evaluated)" in verdict
    assert "1 without results" in verdict
    assert [q for q, _, _ in quality._failures(record)] == ["f1"]  # errors are not failures


def test_retrieval_runs_count_failures(tmp_path):
    rows = [_retrieval_row("q1"), _retrieval_row("q2", passed=False)]
    record = _write(tmp_path, "r.json", "retrieval", rows)
    assert record.status == catalog.COMPLETE
    assert (record.counts.passed, record.counts.failed, record.counts.errors) == (1, 1, 0)


def test_refusal_table_leaves_ungraded_rows_out(tmp_path):
    rows = [
        _answers_row("u1", unanswerable=True, outcome="no_answer"),
        _answers_row("u2", unanswerable=True, graded=False, outcome="no_answer"),
    ]
    record = _write(tmp_path, "z.json", "answers", rows)
    counts = quality.refusal_matrix(record)
    assert counts["correct_refusal"] == 1 and counts["errored"] == 1


def test_error_sample_size_is_the_row_count_denominator(tmp_path):
    rows = [_answers_row("q1"), _answers_row("q2", error="x")]
    record = _write(tmp_path, "d.json", "answers", rows)
    assert catalog.sample_sizes(record.data)["errors"] == 2  # errors counted out of every row
    assert record.data["summary"]["errors"] == 1  # the count itself


def test_refusal_and_comparability_wording_is_precise():
    html = quality.refusal_html(None, None)
    assert "Answer text is never parsed to guess a refusal" in html
    assert "result.outcome = no_answer" in html and "result.refused" in html
    names = {m.name: m for m in quality.METRICS}
    assert "÷ answerable questions that were graded" in names["False refusal rate"].how
    assert "÷ all unanswerable questions" in names["Refusal accuracy - retrieval"].how
    assert "not directly comparable" in names["Keyword MRR"].week5
    assert "must not be compared directly" in quality.methodology_html()
    assert names["Recall@K"].key is None and names["Precision@K"].key is None
