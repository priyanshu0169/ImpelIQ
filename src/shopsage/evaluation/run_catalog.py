"""
The catalogue of saved evaluation runs, for the admin dashboard's Overview and Runs tabs.

Everything here only *reads* `evaluation/results/` and `evaluation/baselines/`: no
function in this module writes, moves or rewrites a run file. Historical runs are
evidence, so they are classified and filtered, never edited.

Status of a run
---------------
* complete    - every test produced a result (answers: no errors). Used by default.
* incomplete  - some tests errored (e.g. the gateway budget ran out mid-run), or the
                file has fewer results than tests. Its pass rate counts the errors as
                failures, so it is kept out of default KPIs and default comparisons.
* archived    - a run in `evaluation/results/discarded/`, kept for the record.
* unreadable  - not valid JSON, or not an evaluation run at all.

Missing metrics stay missing (None): a run without latency figures, or a metric with
no questions behind it, is shown as "n/a", never as zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shopsage.evaluation.compare import (
    BASELINE_DIR,
    METRICS,
    Comparison,
    Delta,
    _verdict,
    compare_runs,
)
from shopsage.evaluation.evaluator import RESULTS_DIR

ARCHIVE_DIR_NAME = "discarded"

COMPLETE = "complete"
INCOMPLETE = "incomplete"
ARCHIVED = "archived"
UNREADABLE = "unreadable"
STATUSES = (COMPLETE, INCOMPLETE, ARCHIVED, UNREADABLE)

KINDS = ("retrieval", "answers")

# The metrics the Overview shows, in order, with a reader-facing name.
OVERVIEW_METRICS: dict[str, list[tuple[str, str]]] = {
    "retrieval": [
        ("pass_rate", "Retrieval pass rate"),
        ("url_mrr", "Page MRR"),
        ("url_hit_rate", "Page hit rate"),
        ("p50_latency_ms", "Latency p50"),
        ("p90_latency_ms", "Latency p90"),
    ],
    "answers": [
        ("pass_rate", "Answer pass rate"),
        ("accuracy", "Accuracy"),
        ("completeness", "Completeness"),
        ("relevance", "Relevance"),
        ("groundedness", "Groundedness"),
        ("citation_hit_rate", "Citation hit rate"),
        ("false_refusal_rate", "False refusal rate"),
        ("p50_latency_ms", "Latency p50"),
        ("p90_latency_ms", "Latency p90"),
    ],
}

# How each metric is written: percentages, 0-1 ratios, 1-5 judge scores, milliseconds.
METRIC_UNITS: dict[str, str] = {
    "pass_rate": "percent",
    "url_hit_rate": "percent",
    "keyword_coverage": "percent",
    "refusal_accuracy": "percent",
    "citation_hit_rate": "percent",
    "false_refusal_rate": "percent",
    "url_mrr": "ratio",
    "url_ndcg": "ratio",
    "mrr": "ratio",
    "ndcg": "ratio",
    "accuracy": "score",
    "completeness": "score",
    "relevance": "score",
    "groundedness": "score",
    "avg_latency_ms": "ms",
    "p50_latency_ms": "ms",
    "p90_latency_ms": "ms",
    "errors": "count",
    "tests": "count",
    "graded": "count",
}


# --- Records -----------------------------------------------------------------------------


@dataclass
class RunRecord:
    """One saved run file, with its classification. `data` is the parsed JSON."""

    name: str  # path relative to the results folder, e.g. "discarded/2026...-answers.json"
    path: Path
    status: str
    reason: str = ""
    kind: str | None = None
    label: str = ""
    created_at: str = ""
    tests: int | None = None
    graded: int | None = None
    errors: int = 0
    fingerprint: str | None = None
    data: dict[str, Any] = field(default_factory=dict, repr=False)
    counts: QuestionCounts | None = None  # total / completed / passed / failed / missing / errors

    @property
    def is_baseline(self) -> bool:
        return self.name.startswith("baseline:")

    @property
    def display(self) -> str:
        """A one-line name for dropdowns: file, label and status."""
        label = f" · {self.label}" if self.label else ""
        status = "" if self.status == COMPLETE else f" [{self.status}]"
        return f"{self.name}{label}{status}"


def _row_error(row: dict) -> str:
    """
    Why a question row is an evaluation error, or "" when it is not.

    An error is a question that was not evaluated: the row records an error message, or it
    is an answers row without a judge evaluation (summarize_answers counts those as errors:
    errors = rows - graded). A question that was evaluated and scored below the bar is a
    *failure*, not an error.
    """
    result = row.get("result") or {}
    if result.get("error"):
        return str(result["error"])
    if "evaluation" in result and result["evaluation"] is None:
        return "not graded"
    return ""


@dataclass(frozen=True)
class QuestionCounts:
    """How the questions of one run ended. Every count comes from the saved rows."""

    total: int  # questions in the test set (summary.tests; the number of rows if absent)
    with_results: int  # rows saved in the file
    missing: int  # questions with no saved row at all (total - with_results, never < 0)
    errors: int  # rows not evaluated (error message, or answers row without a judge score)
    completed: int  # rows evaluated (with_results - errors)
    passed: int  # completed rows marked passed
    failed: int  # completed rows not passed (completed - passed)


def question_counts(data: dict) -> QuestionCounts:
    rows = [row for row in (data.get("results") or []) if isinstance(row, dict)]
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    tests = summary.get("tests")
    total = tests if isinstance(tests, int) and not isinstance(tests, bool) else len(rows)
    errored = [row for row in rows if _row_error(row)]
    completed = [row for row in rows if not _row_error(row)]
    passed = sum(1 for row in completed if (row.get("result") or {}).get("passed"))
    return QuestionCounts(
        total=total,
        with_results=len(rows),
        missing=max(total - len(rows), 0),
        errors=len(errored),
        completed=len(completed),
        passed=passed,
        failed=len(completed) - passed,
    )


def classify(data: Any, archived: bool = False) -> tuple[str, str]:
    """Return (status, reason) for a parsed run file."""
    if not isinstance(data, dict) or data.get("kind") not in KINDS:
        return UNREADABLE, "not an evaluation run (no retrieval/answers kind)"
    if not isinstance(data.get("summary"), dict):
        return UNREADABLE, "no summary"
    results = data.get("results")
    if not isinstance(results, list):
        return UNREADABLE, "no per-question results"
    if archived:
        return ARCHIVED, f"kept in {ARCHIVE_DIR_NAME}/ for the record"

    counts = question_counts(data)
    summary_errors = data["summary"].get("errors") or 0
    errors = max(
        counts.errors, int(summary_errors) if isinstance(summary_errors, int | float) else 0
    )
    if errors:
        return INCOMPLETE, f"{errors} of {len(results)} questions errored (not graded)"
    if counts.missing:
        return INCOMPLETE, f"only {len(results)} of {counts.total} questions have results"
    return COMPLETE, ""


def _read(path: Path) -> tuple[dict | None, str]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), ""
    except (OSError, UnicodeDecodeError) as error:
        return None, f"cannot read file: {type(error).__name__}"
    except json.JSONDecodeError as error:
        return None, f"invalid JSON (line {error.lineno})"


def read_run(path: Path, name: str | None = None, archived: bool = False) -> RunRecord:
    """Read and classify one run file. Never raises for a bad file: it is 'unreadable'."""
    name = name or path.name
    data, problem = _read(path)
    if data is None:
        return RunRecord(name=name, path=path, status=UNREADABLE, reason=problem)
    status, reason = classify(data, archived)
    summary = data.get("summary") if isinstance(data, dict) else None
    summary = summary if isinstance(summary, dict) else {}
    results = data.get("results") if isinstance(data, dict) else None
    results = results if isinstance(results, list) else []
    counts = question_counts(data) if isinstance(data, dict) else None
    errors = counts.errors if counts else 0
    dataset = data.get("dataset") if isinstance(data, dict) else None
    return RunRecord(
        name=name,
        path=path,
        status=status,
        reason=reason,
        kind=data.get("kind") if isinstance(data, dict) else None,
        label=str(data.get("label") or "") if isinstance(data, dict) else "",
        created_at=str(data.get("created_at") or "") if isinstance(data, dict) else "",
        tests=summary.get("tests") if isinstance(summary.get("tests"), int) else len(results),
        graded=summary.get("graded") if isinstance(summary.get("graded"), int) else None,
        errors=errors,
        fingerprint=(dataset or {}).get("fingerprint") if isinstance(dataset, dict) else None,
        data=data if isinstance(data, dict) else {},
        counts=counts,
    )


def scan_runs(results_dir: Path | None = None) -> list[RunRecord]:
    """Every saved run, newest first: the results folder plus its archive sub-folder."""
    results_dir = results_dir or RESULTS_DIR
    records: list[RunRecord] = []
    if results_dir.is_dir():
        for path in results_dir.glob("*.json"):
            records.append(read_run(path))
        archive = results_dir / ARCHIVE_DIR_NAME
        if archive.is_dir():
            for path in archive.glob("*.json"):
                records.append(read_run(path, f"{ARCHIVE_DIR_NAME}/{path.name}", archived=True))
    # File names start with a YYYYMMDD-HHMMSS stamp, so the base name sorts by time.
    return sorted(records, key=lambda record: (record.path.name, record.name), reverse=True)


def load_baseline(kind: str, baseline_dir: Path | None = None) -> RunRecord | None:
    """The accepted baseline for a kind (evaluation/baselines/<kind>.json), if any."""
    path = (baseline_dir or BASELINE_DIR) / f"{kind}.json"
    if not path.exists():
        return None
    record = read_run(path, name=f"baseline:{kind}")
    return record if record.status != UNREADABLE and record.kind == kind else None


def filter_runs(
    records: list[RunRecord], kind: str | None = None, statuses: tuple[str, ...] = (COMPLETE,)
) -> list[RunRecord]:
    return [
        record
        for record in records
        if (kind in (None, "all") or record.kind == kind) and record.status in statuses
    ]


def default_reference(
    records: list[RunRecord], kind: str, baseline: RunRecord | None = None
) -> RunRecord | None:
    """
    The run the Overview shows by default: the newest *complete* run of this kind on the
    baseline's test set (same dataset fingerprint), so the headline numbers compare like
    with like. Without a baseline, the newest complete run of the kind.
    """
    complete = filter_runs(records, kind, (COMPLETE,))
    if baseline is not None and baseline.fingerprint:
        same_set = [record for record in complete if record.fingerprint == baseline.fingerprint]
        if same_set:
            return same_set[0]
    return complete[0] if complete else None


# --- Metrics with their sample sizes -------------------------------------------------------


def _results(data: dict) -> list[tuple[dict, dict]]:
    rows = []
    for row in data.get("results") or []:
        if isinstance(row, dict):
            rows.append((row.get("test") or {}, row.get("result") or {}))
    return rows


def sample_sizes(data: dict) -> dict[str, int]:
    """How many questions stand behind each summary metric (from the saved rows)."""
    kind = data.get("kind")
    rows = _results(data)
    if not rows:
        return {}
    answerable = [(t, r) for t, r in rows if not t.get("unanswerable")]
    unanswerable = [(t, r) for t, r in rows if t.get("unanswerable")]
    if kind == "retrieval":
        with_keywords = [r for _, r in answerable if r.get("mrr") is not None]
        with_urls = [r for _, r in answerable if r.get("url_mrr") is not None]
        timed = [r for _, r in rows if r.get("latency_ms") is not None]
        sizes = {"pass_rate": len(rows), "tests": len(rows)}
        sizes.update(dict.fromkeys(("mrr", "ndcg", "keyword_coverage"), len(with_keywords)))
        sizes.update(dict.fromkeys(("url_mrr", "url_ndcg", "url_hit_rate"), len(with_urls)))
        sizes["refusal_accuracy"] = len(unanswerable)
        sizes.update(
            dict.fromkeys(("avg_latency_ms", "p50_latency_ms", "p90_latency_ms"), len(timed))
        )
        return sizes

    graded = [(t, r) for t, r in rows if r.get("evaluation") is not None]
    graded_answerable = [(t, r) for t, r in graded if not t.get("unanswerable")]
    graded_unanswerable = [(t, r) for t, r in graded if t.get("unanswerable")]
    cited = [r for _, r in graded_answerable if r.get("citation_hit") is not None]
    sizes = {"pass_rate": len(rows), "tests": len(rows), "graded": len(graded)}
    # The error *count* is summary["errors"] (= rows - graded, see question_counts); this is
    # its denominator - errors are counted out of every question row.
    sizes["errors"] = len(rows)
    sizes.update(
        dict.fromkeys(("accuracy", "completeness", "relevance", "groundedness"), len(graded))
    )
    sizes["citation_hit_rate"] = len(cited)
    sizes["refusal_accuracy"] = len(graded_unanswerable)
    sizes["false_refusal_rate"] = len(graded_answerable)
    sizes.update(dict.fromkeys(("avg_latency_ms", "p50_latency_ms", "p90_latency_ms"), len(graded)))
    return sizes


def metric_value(data: dict, metric: str) -> float | None:
    """A summary metric, or None when it is absent or has no questions behind it."""
    value = (data.get("summary") or {}).get(metric)
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    sizes = sample_sizes(data)
    if metric in sizes and sizes[metric] == 0:
        return None  # e.g. latency 0 when nothing was graded: not a real measurement
    return float(value)


@dataclass
class MetricRow:
    kind: str
    metric: str
    name: str
    unit: str
    current: float | None
    reference: float | None
    n_current: int | None
    n_reference: int | None
    verdict: str  # better | worse | ~ same | n/a
    noise: float | None
    higher_is_better: bool | None

    @property
    def difference(self) -> float | None:
        if self.current is None or self.reference is None:
            return None
        return self.current - self.reference


def _noise(kind: str, metric: str) -> tuple[bool, float] | None:
    for name, higher, band in METRICS.get(kind, []):
        if name == metric:
            return higher, band
    return None


def metric_rows(
    kind: str,
    current: RunRecord | None,
    reference: RunRecord | None,
    metrics: list[tuple[str, str]] | None = None,
) -> list[MetricRow]:
    """Current vs reference for each Overview metric, with sizes and a noise verdict."""
    rows = []
    current_sizes = sample_sizes(current.data) if current else {}
    reference_sizes = sample_sizes(reference.data) if reference else {}
    for metric, name in metrics or OVERVIEW_METRICS[kind]:
        now = metric_value(current.data, metric) if current else None
        then = metric_value(reference.data, metric) if reference else None
        noise = _noise(kind, metric)
        verdict = _verdict(then, now, noise[0], noise[1]) if noise else "n/a"
        rows.append(
            MetricRow(
                kind=kind,
                metric=metric,
                name=name,
                unit=METRIC_UNITS.get(metric, ""),
                current=now,
                reference=then,
                n_current=current_sizes.get(metric) if current else None,
                n_reference=reference_sizes.get(metric) if reference else None,
                verdict=verdict,
                noise=noise[1] if noise else None,
                higher_is_better=noise[0] if noise else None,
            )
        )
    return rows


# --- Questions -----------------------------------------------------------------------------

PASS, FAIL, ERROR = "pass", "fail", "error"


def question_status(result: dict) -> str:
    if _row_error({"result": result}):
        return ERROR
    return PASS if result.get("passed") else FAIL


def question_rows(data: dict) -> list[dict[str, Any]]:
    """One flat row per question, for tables. Errors are their own status, not failures."""
    kind = data.get("kind")
    rows = []
    for test, result in _results(data):
        row: dict[str, Any] = {
            "status": question_status(result),
            "category": test.get("category", ""),
            "question": test.get("question", ""),
        }
        if kind == "retrieval":
            row.update(
                {
                    # Short headers: these columns hold small numbers.
                    "page MRR": result.get("url_mrr"),
                    "kw MRR": result.get("mrr"),
                    "kw %": result.get("keyword_coverage"),
                    "refused": result.get("refused"),
                    "why it failed": result.get("reason", ""),
                    "queries": " | ".join(result.get("search_queries") or []),
                    "top results": " | ".join(
                        str(item.get("title", "")) for item in (result.get("retrieved") or [])[:3]
                    ),
                    "latency ms": result.get("latency_ms"),
                }
            )
        else:
            evaluation = result.get("evaluation") or {}
            row.update(
                {
                    # Short headers: these columns hold 1-5 scores.
                    "acc": evaluation.get("accuracy"),
                    "compl": evaluation.get("completeness"),
                    "rel": evaluation.get("relevance"),
                    "grnd": evaluation.get("groundedness"),
                    "cited page": result.get("citation_hit"),
                    "outcome": result.get("outcome", ""),
                    "why it failed": "" if result.get("error") else result.get("reason", ""),
                    "error": result.get("error", ""),
                    "answer": result.get("answer", ""),
                    "judge feedback": evaluation.get("feedback", ""),
                    "latency ms": result.get("latency_ms") if evaluation else None,
                }
            )
        rows.append(row)
    return rows


def graded_pass_rate(data: dict) -> float | None:
    """Pass rate over questions that were actually graded (errors left out)."""
    statuses = [question_status(result) for _, result in _results(data)]
    graded = [status for status in statuses if status != ERROR]
    if not graded:
        return None
    return 100.0 * sum(1 for status in graded if status == PASS) / len(graded)


# --- Comparing two runs ------------------------------------------------------------------------


class IncompatibleRuns(ValueError):
    """The two runs cannot be compared at all (different kinds, or unreadable)."""


@dataclass
class PairComparison:
    base: Comparison  # warnings, setting changes, metric and category deltas
    newly_failing: list[tuple[str, str]] = field(default_factory=list)  # (question, reason)
    newly_passing: list[str] = field(default_factory=list)
    errored: list[tuple[str, str]] = field(default_factory=list)  # errored in the newer run
    recovered: list[tuple[str, str]] = field(default_factory=list)  # errored before, graded now
    only_before: list[str] = field(default_factory=list)
    only_after: list[str] = field(default_factory=list)
    shared: int = 0


def compare_records(before: RunRecord, after: RunRecord) -> PairComparison:
    """
    Compare two saved runs of the same kind. The like-for-like warnings, setting changes
    and noise verdicts come from compare.py (the same rules as `shopsage compare`);
    per question, errors are reported separately and never counted as regressions.
    """
    for record in (before, after):
        if record.status == UNREADABLE or not record.data:
            raise IncompatibleRuns(f"{record.name} is unreadable: {record.reason}")
    if before.kind != after.kind:
        raise IncompatibleRuns(
            f"cannot compare a {before.kind} run with a {after.kind} run - pick two runs of one kind"
        )
    base = compare_runs(before.data, after.data, before.name, after.name)
    # compare.py's own per-question lists count errors as failures; ours separate them.
    base.regressions, base.fixes = [], []
    result = PairComparison(base=base)
    for record in (before, after):
        if record.status == INCOMPLETE:
            base.warnings.insert(0, f"{record.name} is incomplete: {record.reason}")

    then = {test.get("question"): res for test, res in _results(before.data)}
    now = {test.get("question"): res for test, res in _results(after.data)}
    for question, res in now.items():
        if question not in then:
            result.only_after.append(question)
            continue
        result.shared += 1
        old, new = question_status(then[question]), question_status(res)
        if new == ERROR:
            result.errored.append((question, str(res.get("error", ""))[:200]))
        elif old == ERROR:
            result.recovered.append((question, new))
        elif old == PASS and new == FAIL:
            result.newly_failing.append((question, str(res.get("reason", ""))))
        elif old == FAIL and new == PASS:
            result.newly_passing.append(question)
    result.only_before = [question for question in then if question not in now]
    return result


def delta_rows(comparison: Comparison) -> list[Delta]:
    return comparison.metrics
