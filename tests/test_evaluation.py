"""
The evaluation tooling itself: failure reasons, answer pass/citation metrics, the test
set checker, and baseline comparison. Offline - fake retriever, fake assistant, fake judge.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import shopsage.evaluation.compare as compare_module
import shopsage.evaluation.evaluator as evaluator_module
from shopsage.evaluation.compare import compare_runs, format_comparison, set_baseline
from shopsage.evaluation.dataset_check import check_tests
from shopsage.evaluation.evaluator import (
    AnswerEval,
    dataset_fingerprint,
    evaluate_answer,
    evaluate_retrieval,
    save_run,
    summarize_answers,
)
from shopsage.evaluation.metrics import percentile
from shopsage.evaluation.test_data import TestQuestion
from shopsage.rag.assistant import TurnResult
from shopsage.rag.models import RetrievedChunk, Source
from shopsage.rag.query_planner import QueryPlan
from shopsage.rag.retriever import RetrievalResult
from shopsage.site_profile import Retrieval


def chunk(url: str | None, text: str, content_type: str = "page") -> RetrievedChunk:
    return RetrievedChunk(id=text[:8], text=text, url=url, title="T", content_type=content_type)


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks

    async def retrieve(self, question, history=None, settings=None) -> RetrievalResult:
        plan = QueryPlan(standalone_question=question, search_queries=[question])
        return RetrievalResult(question=question, plan=plan, chunks=self.chunks)


class FakeAssistant:
    # The judge's context labels dates by the profile's content sections (none here).
    profile = SimpleNamespace(content=SimpleNamespace(sections=()))

    def __init__(self, turn: TurnResult) -> None:
        self.turn = turn

    async def answer_question(self, question, history=None, settings=None) -> TurnResult:
        return self.turn


def test_percentile_is_nearest_rank():
    values = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    assert percentile(values, 50) == 500 and percentile(values, 90) == 900
    assert percentile([], 50) == 0.0


async def test_retrieval_failure_reasons():
    test = TestQuestion(
        question="Who is the CEO?", keywords=["John", "Exampleton"], expected_urls=["/leadership"]
    )
    wrong_page = FakeRetriever([chunk("https://x.test/blog/a", "John said hello")])
    result = await evaluate_retrieval(wrong_page, test)
    assert not result.passed
    assert result.reason == "expected page not in top results; missing keywords: Exampleton"

    refused = await evaluate_retrieval(FakeRetriever([]), test)
    assert refused.reason.startswith("refused")

    unanswerable = TestQuestion(question="Bitcoin price?", unanswerable=True)
    leaked = await evaluate_retrieval(wrong_page, unanswerable)
    assert not leaked.passed and leaked.reason == "should refuse, but retrieved 1 chunks"

    good = FakeRetriever([chunk("https://x.test/leadership", "John Smith, Exampleton")])
    assert (await evaluate_retrieval(good, test)).reason == ""


def _judge_returning(**scores):
    async def judge(test, answer, context):
        values = {"accuracy": 5, "completeness": 5, "relevance": 5, "groundedness": 5, **scores}
        return AnswerEval(feedback="ok", **values)

    return judge


async def test_answer_pass_citation_and_refusal(monkeypatch):
    test = TestQuestion(
        question="Latest news?", expected_urls=["/news/ora"], reference_answer="ORA"
    )

    # Right answer, but it cites an old article: passes on the judge, misses on citations.
    monkeypatch.setattr(evaluator_module, "_judge", _judge_returning())
    stale = TurnResult(
        answer="ORA launched", sources=[Source(title="Old", url="https://x.test/news/2017")]
    )
    result = await evaluate_answer(FakeAssistant(stale), test)
    assert (
        result.passed
        and result.citation_hit is False
        and result.sources == ["https://x.test/news/2017"]
    )

    cited = TurnResult(
        answer="ORA launched", sources=[Source(title="ORA", url="https://x.test/news/ora")]
    )
    assert (await evaluate_answer(FakeAssistant(cited), test)).citation_hit is True

    # Invented facts: the judge's groundedness fails it, and the reason says so.
    monkeypatch.setattr(evaluator_module, "_judge", _judge_returning(groundedness=2))
    invented = await evaluate_answer(FakeAssistant(cited), test)
    assert not invented.passed and invented.reason == "groundedness 2"

    # Wrongly refused.
    monkeypatch.setattr(evaluator_module, "_judge", _judge_returning(accuracy=1))
    refused = await evaluate_answer(
        FakeAssistant(TurnResult(answer="Sorry", outcome="no_answer")), test
    )
    assert refused.reason.startswith("refused although the site has the answer")

    unanswerable = TestQuestion(question="Price?", unanswerable=True)
    monkeypatch.setattr(evaluator_module, "_judge", _judge_returning())
    declined = await evaluate_answer(
        FakeAssistant(TurnResult(answer="Sorry", outcome="no_answer")), unanswerable
    )

    summary = summarize_answers(
        [(test, result), (test, invented), (test, refused), (unanswerable, declined)]
    )
    assert summary["pass_rate"] == 50.0
    # Answerable rows: stale citation (miss), right citation (hit), refused (no citation = miss).
    assert summary["citation_hit_rate"] == pytest.approx(100 / 3)
    assert summary["refusal_accuracy"] == 100.0
    assert summary["false_refusal_rate"] == pytest.approx(100 / 3)


def test_check_tests_catches_tests_that_cannot_fail_or_cannot_pass():
    chunks = [chunk(f"https://acme-learning.example/blog/{n}", "boilerplate footer") for n in range(8)]
    chunks += [
        chunk("https://acme-learning.example/about-us/leadership", "John Smith, Founder & CEO"),
        chunk(None, "- Products Link: https://lumik-platform.example/", "navigation"),
    ]
    tests = [
        TestQuestion(
            question="CEO?",
            keywords=["John Smith"],
            expected_urls=["/leadership"],
            reference_answer="x",
        ),
        TestQuestion(
            question="Products?", expected_urls=["lumik-platform.example"], reference_answer="x"
        ),
        TestQuestion(question="Anything", expected_urls=["acme-learning.example/"], reference_answer="x"),
        TestQuestion(
            question="Missing",
            expected_urls=["/nowhere"],
            keywords=["unicorn"],
            reference_answer="x",
        ),
        TestQuestion(
            question="Wrong page",
            expected_urls=["/blog/1"],
            keywords=["John"],
            reference_answer="x",
        ),
        TestQuestion(question="Price?", unanswerable=True, keywords=["price"]),
    ]
    report = check_tests(tests, chunks)
    text = "\n".join(report.errors)
    assert "'CEO?'" not in text and "'Products?'" not in text  # navigation links count
    assert "'acme-learning.example/' matches 9 of 10 chunks - the test can never fail" in text
    assert "'/nowhere' is not in the knowledge base" in text and "'unicorn' is not in" in text
    assert "keyword 'John' is not on any expected page" in text
    assert "unanswerable tests must not expect" in text
    assert not report.ok


def _run(passed: dict[str, bool], **summary) -> dict:
    tests = [TestQuestion(question=q) for q in passed]
    return {
        "kind": "retrieval",
        "settings": {"top_k": 8},
        "models": {"answer": "m"},
        "dataset": {"tests": len(tests), "fingerprint": dataset_fingerprint(tests)},
        "corpus": {"chunks": 100},
        "concurrency": {"parallel_questions": 4},
        "summary": {"pass_rate": 80.0, "url_mrr": 0.80, "p50_latency_ms": 10000, **summary},
        "categories": {"news": {"pass_rate": 50.0, "url_mrr": 0.5}},
        "results": [
            {
                "test": {"question": q},
                "result": {
                    "passed": ok,
                    "reason": "" if ok else "expected page not in top results",
                },
            }
            for q, ok in passed.items()
        ],
    }


def test_compare_separates_real_changes_from_noise():
    baseline = _run({"a": True, "b": False, "c": True})
    run = _run(
        {"a": True, "b": True, "c": False}, url_mrr=0.81, pass_rate=90.0, p50_latency_ms=5000
    )
    run["settings"] = {"top_k": 6}
    run["categories"] = {"news": {"pass_rate": 100.0, "url_mrr": 0.9}}

    comparison = compare_runs(baseline, run)
    verdicts = {d.metric: d.verdict for d in comparison.metrics}
    assert verdicts["pass_rate"] == "better" and verdicts["url_mrr"] == "~ same"
    assert verdicts["p50_latency_ms"] == "better"  # lower latency is better
    assert comparison.setting_changes == ["top_k: 8 -> 6"]
    assert comparison.regressions == [("c", "expected page not in top results")]
    assert comparison.fixes == ["b"]
    assert comparison.warnings == []  # same test set, models and corpus
    assert "▲ better" in format_comparison(comparison)

    different = _run({"a": True, "z": True})
    assert any("test set differs" in w for w in compare_runs(baseline, different).warnings)


def test_save_run_and_baseline_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator_module, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(compare_module, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(compare_module, "BASELINE_DIR", tmp_path / "baselines")
    test = TestQuestion(question="q", category="news")
    rows = [(test, evaluator_module.RetrievalEval(refused=False, passed=True))]
    path = save_run("retrieval", {"pass_rate": 100.0}, rows, Retrieval(), corpus={"chunks": 3})

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["dataset"]["fingerprint"] == dataset_fingerprint([test])
    assert saved["categories"]["news"]["pass_rate"] == 100.0 and saved["corpus"] == {"chunks": 3}
    assert set(saved["models"]) == {"answer", "utility", "judge", "embedding"}

    baseline = set_baseline("retrieval")
    assert baseline == tmp_path / "baselines" / "retrieval.json"
    with pytest.raises(ValueError):
        set_baseline("answers", path)
