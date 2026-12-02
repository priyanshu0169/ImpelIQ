"""
Baseline -> change -> evaluate -> compare.

A baseline is a saved evaluation run, copied to evaluation/baselines/<kind>.json so
it is kept in version control (evaluation/results/ is not). After a change, run the
evaluation again and compare:

    shopsage evaluate retrieval            # prints the comparison automatically
    shopsage compare retrieval             # newest run vs. the baseline
    shopsage baseline retrieval            # accept the newest run as the new baseline

Two things make a comparison honest:

* Like for like. Runs on a different test set, models or corpus are not comparable,
  so differences there are listed first, as warnings. Differences in the retrieval
  *settings* are listed too: they are usually the change being measured.
* Noise. LLM steps (query planning, reranking, answering, judging) vary between
  identical runs. A delta inside the noise band is reported as "~ same", not as a win
  or a loss. The bands below come from repeating the baseline run unchanged
  (see evaluation/BASELINE.md).
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from shopsage.evaluation.evaluator import RESULTS_DIR
from shopsage.settings import PROJECT_ROOT

BASELINE_DIR = PROJECT_ROOT / "evaluation" / "baselines"

# (metric, higher_is_better, noise band). Deltas within the band are "~ same".
# Bands measured on 2026-10-28/29 by running the unchanged baseline twice (two retrieval
# pairs, one answer pair): each is a little above the largest difference seen.
METRICS = {
    "retrieval": [
        ("pass_rate", True, 5.0),  # seen: 0.0, 4.2
        ("url_mrr", True, 0.04),  # seen: 0.005, 0.033
        ("url_ndcg", True, 0.04),  # seen: 0.005, 0.026
        ("url_hit_rate", True, 3.0),  # seen: 1.2, 1.2
        ("mrr", True, 0.04),  # seen: 0.010, 0.029
        ("ndcg", True, 0.04),  # seen: 0.004, 0.026
        ("keyword_coverage", True, 3.0),  # seen: 0.0, 0.8
        ("refusal_accuracy", True, 20.0),  # seen: 10, 20 (1 question = 10 points)
        ("p50_latency_ms", False, 2000),  # seen: 273, 521
        ("p90_latency_ms", False, 15000),  # seen: 1708, 12634 - the tail is very noisy
    ],
    "answers": [
        ("pass_rate", True, 7.0),  # seen: 5.2
        ("accuracy", True, 0.15),  # seen: 0.04
        ("completeness", True, 0.2),  # seen: 0.11
        ("relevance", True, 0.15),  # seen: 0.01
        ("groundedness", True, 0.25),  # seen: 0.16
        ("citation_hit_rate", True, 5.0),  # seen: 1.2
        ("refusal_accuracy", True, 10.0),  # seen: 0
        ("false_refusal_rate", False, 2.0),  # seen: 0
        ("p50_latency_ms", False, 8000),  # seen: 6595 (gateway speed varies)
        ("p90_latency_ms", False, 10000),  # seen: 7435
        ("errors", False, 0),
    ],
}
# The one or two numbers per category worth watching.
CATEGORY_METRICS = {"retrieval": ["pass_rate", "url_mrr"], "answers": ["pass_rate", "accuracy"]}
# How many single questions flipped pass/fail between two identical runs. A change that
# moves fewer questions than this is indistinguishable from noise question-by-question.
FLIP_NOISE = {"retrieval": 3, "answers": 11}


@dataclass
class Delta:
    metric: str
    baseline: float | None
    run: float | None
    verdict: str  # "better", "worse", "~ same", "n/a"

    @property
    def change(self) -> float | None:
        if self.baseline is None or self.run is None:
            return None
        return self.run - self.baseline


@dataclass
class Comparison:
    kind: str
    baseline_file: str
    run_file: str
    warnings: list[str] = field(default_factory=list)
    setting_changes: list[str] = field(default_factory=list)
    metrics: list[Delta] = field(default_factory=list)
    categories: list[tuple[str, Delta]] = field(default_factory=list)
    regressions: list[tuple[str, str]] = field(default_factory=list)  # (question, why it fails now)
    fixes: list[str] = field(default_factory=list)


# --- Files -------------------------------------------------------------------------------


def baseline_path(kind: str) -> Path:
    return BASELINE_DIR / f"{kind}.json"


def latest_run(kind: str) -> Path:
    runs = sorted(RESULTS_DIR.glob(f"*-{kind}.json"))
    if not runs:
        raise FileNotFoundError(f"No saved {kind} runs in {RESULTS_DIR}")
    return runs[-1]


def load_run(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def set_baseline(kind: str, run: Path | None = None) -> Path:
    """Copy a run (default: the newest) to evaluation/baselines/<kind>.json."""
    source = run or latest_run(kind)
    data = load_run(source)
    if data.get("kind") != kind:
        raise ValueError(f"{source.name} is a {data.get('kind')} run, not {kind}")
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    target = baseline_path(kind)
    shutil.copyfile(source, target)
    return target


# --- Comparing ---------------------------------------------------------------------------


def _verdict(baseline, run, higher_is_better: bool, noise: float) -> str:
    if baseline is None or run is None:
        return "n/a"
    change = run - baseline
    if abs(change) <= noise:
        return "~ same"
    return "better" if (change > 0) == higher_is_better else "worse"


def compare_runs(
    baseline: dict, run: dict, baseline_file: str = "", run_file: str = ""
) -> Comparison:
    kind = run.get("kind", "")
    result = Comparison(kind=kind, baseline_file=baseline_file, run_file=run_file)
    if baseline.get("kind") != kind:
        raise ValueError(f"cannot compare a {baseline.get('kind')} run with a {kind} run")

    # 1. Is it like for like?
    for key, label in (
        ("dataset", "test set"),
        ("models", "models"),
        ("corpus", "knowledge base"),
        ("concurrency", "concurrency (affects latency)"),
    ):
        before, after = baseline.get(key) or {}, run.get(key) or {}
        if before and after and before != after:
            result.warnings.append(f"{label} differs: {before} -> {after}")
        elif not before or not after:
            result.warnings.append(
                f"{label} not recorded in one of the runs - cannot confirm it matches"
            )
    for name, value in (run.get("settings") or {}).items():
        old = (baseline.get("settings") or {}).get(name)
        if old != value:
            result.setting_changes.append(f"{name}: {old} -> {value}")

    # 2. Headline metrics, then per category.
    for metric, higher, noise in METRICS.get(kind, []):
        old, new = baseline["summary"].get(metric), run["summary"].get(metric)
        result.metrics.append(Delta(metric, old, new, _verdict(old, new, higher, noise)))
    noise_of = {metric: (higher, noise) for metric, higher, noise in METRICS.get(kind, [])}
    old_categories, new_categories = baseline.get("categories") or {}, run.get("categories") or {}
    total = (run.get("summary") or {}).get("tests") or 1
    for category in sorted(set(old_categories) & set(new_categories)):
        size = new_categories[category].get("tests") or 1
        for metric in CATEGORY_METRICS.get(kind, []):
            old, new = old_categories[category].get(metric), new_categories[category].get(metric)
            higher, noise = noise_of[metric]
            # A small category is noisier than the whole set: widen the band by
            # sqrt(total / size), and for pass rates require at least two questions to move.
            noise *= math.sqrt(total / size)
            if metric == "pass_rate":
                noise = max(noise, 200.0 / size - 0.01)
            result.categories.append(
                (category, Delta(metric, old, new, _verdict(old, new, higher, noise)))
            )

    # 3. Which questions changed outcome (matched by question text).
    before = {row["test"]["question"]: row["result"] for row in baseline.get("results", [])}
    for row in run.get("results", []):
        question, now = row["test"]["question"], row["result"]
        then = before.get(question)
        if then is None:
            continue
        if then.get("passed") and not now.get("passed"):
            result.regressions.append((question, now.get("reason", "")))
        elif not then.get("passed") and now.get("passed"):
            result.fixes.append(question)
    return result


def compare_with_baseline(
    kind: str, run: Path | None = None, against: Path | None = None
) -> Comparison:
    run = run or latest_run(kind)
    against = against or baseline_path(kind)
    if not against.exists():
        raise FileNotFoundError(
            f"No baseline at {against}. Create one with: shopsage baseline {kind}"
        )
    return compare_runs(load_run(against), load_run(run), against.name, run.name)


# --- Formatting ----------------------------------------------------------------------------


def _number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3f}".rstrip("0").rstrip(".")


def _signed(value: float | None) -> str:
    if value is None:
        return ""
    text = _number(abs(value))
    return f"+{text}" if value > 0 else (f"-{text}" if value < 0 else "0")


MARK = {"better": "▲ better", "worse": "▼ worse", "~ same": "~ same", "n/a": ""}


def format_comparison(c: Comparison) -> str:
    """Markdown: readable in a terminal and in the admin dashboard."""
    lines = [f"### {c.kind}: `{c.run_file}` vs baseline `{c.baseline_file}`", ""]
    for warning in c.warnings:
        lines.append(f"> ⚠ {warning}")
    if c.setting_changes:
        lines.append(
            "**Settings changed (the change being measured?):** " + "; ".join(c.setting_changes)
        )
    lines += ["", "| metric | baseline | run | change | verdict |", "|---|---:|---:|---:|---|"]
    for d in c.metrics:
        lines.append(
            f"| {d.metric} | {_number(d.baseline)} | {_number(d.run)} | {_signed(d.change)} | {MARK[d.verdict]} |"
        )
    moved = [(category, d) for category, d in c.categories if d.verdict in ("better", "worse")]
    if moved:
        lines += [
            "",
            "**Categories that moved beyond noise** (small categories: confirm with a second run):",
            "",
        ]
        lines += [
            f"- {category} {d.metric}: {_number(d.baseline)} -> {_number(d.run)} ({MARK[d.verdict]})"
            for category, d in moved
        ]
    lines += [
        "",
        f"_Per question: about {FLIP_NOISE.get(c.kind, 0)} of ~96 questions flip pass/fail between "
        "two identical runs, so trust a flip only if it repeats in a second run._",
        "",
        f"**Newly failing ({len(c.regressions)}):**",
    ]
    lines += [f"- {q} — {why}" for q, why in c.regressions] or ["- none"]
    lines += ["", f"**Newly passing ({len(c.fixes)}):**"]
    lines += [f"- {q}" for q in c.fixes] or ["- none"]
    return "\n".join(lines)
