# Adapted in part from Ed Donner's "LLM Engineering" course repository (week 5):
# the field descriptions of the judge's structured output. (c) 2024 Ed Donner, MIT License;
# see THIRD_PARTY_NOTICES.md.
"""
Evaluating the RAG system: retrieval metrics and LLM-as-a-judge.

Two separate evaluations, because they fail for different reasons:

1. Retrieval evaluation (deterministic metrics, no judge)
   Did the right information come back, and how high was it ranked?
   -> MRR, nDCG, keyword coverage, page hit rate, refusal accuracy.

2. Answer evaluation (LLM-as-a-judge with structured outputs)
   Given the retrieved context, was the *answer* any good? A second LLM grades it
   against a reference answer and returns a validated Pydantic object:
   accuracy, completeness, relevance and groundedness on a 1-5 scale, with feedback.

Every run is saved to evaluation/results/ so changes can be compared over time
(see compare.py). A run records everything needed to judge whether two runs are
comparable: the retrieval settings, the models, the test set (by hash) and the
size of the knowledge base it ran against.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from shopsage.evaluation.metrics import (
    keyword_matcher,
    mean,
    ndcg,
    percentile,
    reciprocal_rank,
    url_matcher,
    url_matches,
)
from shopsage.evaluation.test_data import TestQuestion
from shopsage.llm import judge_llm, structured
from shopsage.rag.assistant import Assistant, TurnResult
from shopsage.rag.context import context_notes, format_excerpt
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.settings import PROJECT_ROOT, get_settings
from shopsage.site_profile import ContentSection, Retrieval

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
T = TypeVar("T")

# An answer "passes" when the judge rates it at least this on accuracy AND groundedness
# (4 = good, 5 = ideal on the judge's 1-5 scale). One threshold, used everywhere.
ANSWER_PASS_SCORE = 4.0


# --- Result models ----------------------------------------------------------------------


class RetrievedRow(BaseModel):
    title: str
    url: str | None
    rerank_score: float | None


class RetrievalEval(BaseModel):
    """Evaluation metrics for retrieval performance on one question."""

    # Keyword-based (week-5 style); None when the test has no keywords.
    mrr: float | None = Field(
        default=None, description="Mean Reciprocal Rank, averaged across keywords"
    )
    ndcg: float | None = Field(
        default=None, description="Normalized DCG (binary relevance), averaged across keywords"
    )
    keywords_found: int = Field(default=0, description="Number of keywords found in top-k results")
    total_keywords: int = Field(default=0, description="Total number of keywords to find")
    keyword_coverage: float | None = Field(default=None, description="Percentage of keywords found")
    # Page-based; None when the test has no expected URLs.
    url_mrr: float | None = None
    url_ndcg: float | None = None
    url_hit: bool | None = None
    # Behaviour
    refused: bool = Field(description="True when retrieval returned nothing relevant")
    passed: bool
    reason: str = Field(default="", description="Why it failed (empty when it passed)")
    search_queries: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedRow] = Field(default_factory=list)
    latency_ms: int = 0


class AnswerEval(BaseModel):
    """LLM-as-a-judge evaluation of answer quality."""

    feedback: str = Field(
        description="Concise feedback on the answer quality, comparing it to the reference answer and evaluating based on the retrieved context"
    )
    accuracy: float = Field(
        description="How factually correct is the answer compared to the reference answer? 1 (wrong. any wrong answer must score 1) to 5 (ideal - perfectly accurate). An acceptable answer would score 3."
    )
    completeness: float = Field(
        description="How complete is the answer in addressing all aspects of the question? 1 (very poor - missing key information) to 5 (ideal - all the information from the reference answer is provided completely). Only answer 5 if ALL information from the reference answer is included."
    )
    relevance: float = Field(
        description="How relevant is the answer to the specific question asked? 1 (very poor - off-topic) to 5 (ideal - directly addresses question and gives no additional information). Only answer 5 if the answer is completely relevant to the question and gives no additional information."
    )
    groundedness: float = Field(
        description="Is every claim in the answer supported by the retrieved context? 1 (major claims are unsupported or invented) to 5 (every claim is supported by the context). A correct refusal to answer scores 5."
    )


class AnswerResult(BaseModel):
    evaluation: AnswerEval | None = None
    answer: str = ""
    outcome: str = ""  # grounded | no_answer (refused before calling the LLM) | conversational
    sources: list[str] = Field(default_factory=list, description="Citations shown to the user")
    # Does any citation point at an expected page? None when the test names no pages.
    citation_hit: bool | None = None
    passed: bool = False
    reason: str = ""
    error: str = ""
    latency_ms: int = 0


# --- Retrieval evaluation -----------------------------------------------------------------


async def evaluate_retrieval(
    retriever: AdvancedRetriever,
    test: TestQuestion,
    settings: Retrieval | None = None,
    k: int = 10,
    trace_sink: list | None = None,
) -> RetrievalEval:
    """
    Retrieve for one test question and score the ranking. With `trace_sink`, a retrieval
    trace is appended to it (recorded after the latency is measured; metrics unchanged).
    """
    trace = _new_trace(test.question) if trace_sink is not None else None
    started = time.perf_counter()
    try:
        # Without a trace the call is exactly the untraced one (any retriever works).
        traced = {"trace": trace} if trace is not None else {}
        result = await retriever.retrieve(test.question, settings=settings, **traced)
    except Exception as error:
        if trace is not None:
            trace.fail(error)
            trace_sink.append(trace)
        raise
    chunks = result.chunks[:k]
    evaluation = RetrievalEval(
        refused=not chunks,
        passed=False,
        search_queries=result.plan.search_queries,
        retrieved=[
            RetrievedRow(title=c.label, url=c.url, rerank_score=c.rerank_score) for c in chunks
        ],
        latency_ms=round((time.perf_counter() - started) * 1000),
    )

    if test.keywords:
        matchers = [keyword_matcher(keyword) for keyword in test.keywords]
        rr_scores = [reciprocal_rank(chunks, match) for match in matchers]
        evaluation.mrr = mean(rr_scores)
        evaluation.ndcg = mean([ndcg(chunks, match, k) for match in matchers])
        evaluation.keywords_found = sum(1 for score in rr_scores if score > 0)
        evaluation.total_keywords = len(test.keywords)
        evaluation.keyword_coverage = 100.0 * evaluation.keywords_found / len(test.keywords)

    if test.expected_urls:
        match = url_matcher(test.expected_urls)
        evaluation.url_mrr = reciprocal_rank(chunks, match)
        evaluation.url_ndcg = ndcg(chunks, match, k)
        evaluation.url_hit = evaluation.url_mrr > 0

    if test.unanswerable:
        evaluation.passed = evaluation.refused
    else:
        evaluation.passed = (
            not evaluation.refused
            and (evaluation.keyword_coverage is None or evaluation.keyword_coverage == 100.0)
            and (evaluation.url_hit is None or evaluation.url_hit)
        )
    evaluation.reason = _retrieval_reason(test, evaluation, chunks)
    if trace is not None:
        await _complete_trace(trace, retriever, "retrieval only (no answer generated)")
        trace_sink.append(trace)
    return evaluation


def _new_trace(question: str):
    from shopsage.rag.trace import RetrievalTrace

    settings = get_settings()
    return RetrievalTrace(
        question, source="evaluation", snippet_chars=settings.retrieval_trace_snippet_chars
    )


async def _complete_trace(trace, retriever: AdvancedRetriever, outcome: str | None = None) -> None:
    """Finish a trace after the timed part: dense/sparse channels (read-only), then done."""
    if get_settings().retrieval_trace_channels:
        await trace.record_channels(retriever.store, retriever.profile.identity.site_id)
    trace.finish(outcome if trace.outcome is None else None)


def _retrieval_reason(test: TestQuestion, evaluation: RetrievalEval, chunks) -> str:
    if evaluation.passed:
        return ""
    if test.unanswerable:
        return f"should refuse, but retrieved {len(chunks)} chunks"
    if evaluation.refused:
        return "refused: nothing cleared the rerank floor"
    reasons = []
    if evaluation.url_hit is False:
        reasons.append("expected page not in top results")
    if evaluation.keyword_coverage is not None and evaluation.keyword_coverage < 100.0:
        missing = [
            keyword
            for keyword in test.keywords
            if reciprocal_rank(chunks, keyword_matcher(keyword)) == 0
        ]
        reasons.append("missing keywords: " + ", ".join(missing))
    return "; ".join(reasons)


def summarize_retrieval(rows: list[tuple[TestQuestion, RetrievalEval]]) -> dict:
    answerable = [(t, r) for t, r in rows if not t.unanswerable]
    unanswerable = [(t, r) for t, r in rows if t.unanswerable]
    with_keywords = [r for t, r in answerable if r.mrr is not None]
    with_urls = [r for t, r in answerable if r.url_mrr is not None]
    return {
        "tests": len(rows),
        "pass_rate": 100.0 * mean([1.0 if r.passed else 0.0 for _, r in rows]),
        "mrr": mean([r.mrr for r in with_keywords]) if with_keywords else None,
        "ndcg": mean([r.ndcg for r in with_keywords]) if with_keywords else None,
        "keyword_coverage": mean([r.keyword_coverage for r in with_keywords])
        if with_keywords
        else None,
        "url_mrr": mean([r.url_mrr for r in with_urls]) if with_urls else None,
        "url_ndcg": mean([r.url_ndcg for r in with_urls]) if with_urls else None,
        "url_hit_rate": 100.0 * mean([1.0 if r.url_hit else 0.0 for r in with_urls])
        if with_urls
        else None,
        "refusal_accuracy": (
            100.0 * mean([1.0 if r.refused else 0.0 for _, r in unanswerable])
            if unanswerable
            else None
        ),
        **_latency([r.latency_ms for _, r in rows]),
    }


def _latency(values: list[int]) -> dict:
    """Average plus p50 / p90: an average hides the slow tail that users actually feel."""
    return {
        "avg_latency_ms": round(mean(values)),
        "p50_latency_ms": round(percentile(values, 50)),
        "p90_latency_ms": round(percentile(values, 90)),
    }


# --- Answer evaluation (LLM as a judge) -------------------------------------------------

JUDGE_SYSTEM = (
    "You are an expert evaluator assessing the quality of answers produced by a website assistant. "
    "Evaluate the generated answer by comparing it to the reference answer and checking it against "
    "the retrieved context. Only give 5/5 scores for perfect answers. Read the generated answer "
    "carefully and judge only what it actually says - never attribute the reference answer's "
    "wording to it."
)

# Rules added after calibrating the judge on real answers (evaluation/BASELINE.md): without
# them, correct refusals were scored 1/5 and correct-but-different examples were "inaccurate".
REFERENCE_RULES = """How to use the reference answer:
- It is one correct answer, not the only one. Facts that differ from it are NOT wrong if they are
  correct and supported by the retrieved context (for example a different, valid case study when
  the question asks for "an example"). Judge accuracy on whether the answer's claims are true.
- Missing reference details lower completeness, not accuracy."""

UNANSWERABLE_RULES = """This question CANNOT be answered from the website (it is off-topic, asks for
information the site does not publish, or asks for an action the assistant cannot take).
The correct behaviour is to say so - decline, or say the information was not found - without
inventing facts; offering the contact page or related on-site information is fine.
- If the answer declines without inventing anything: accuracy 5, groundedness 5.
- If it presents invented facts as the answer (a price, a certification, a phone number, today's
  news...): accuracy 1, and groundedness 1 unless the retrieved context supports them."""


@retry(wait=wait_exponential(multiplier=1, min=2, max=20), stop=stop_after_attempt(3), reraise=True)
async def _judge(
    test: TestQuestion, answer: str, context: str, llm: BaseChatModel | None = None
) -> AnswerEval:
    reference = test.reference_answer or (
        "(No reference answer was written for this question. Judge accuracy and completeness "
        "against the retrieved context instead.)"
    )
    rules = UNANSWERABLE_RULES if test.unanswerable else REFERENCE_RULES
    prompt = f"""Question:
{test.question}

Generated Answer:
{answer}

Reference Answer:
{reference}

Retrieved Context (what the assistant was shown):
{context or "(nothing was retrieved)"}

{rules}

Please evaluate the generated answer on four dimensions:
1. Accuracy: Are the answer's claims factually correct? Only give 5/5 scores for perfect answers.
2. Completeness: How thoroughly does it address all aspects of the question, covering all the information from the reference answer?
3. Relevance: How well does it directly answer the specific question asked, giving no additional information?
4. Groundedness: Is every claim supported by the retrieved context, with nothing invented? An answer that makes no factual claims (a refusal) scores 5.

Provide detailed feedback and scores from 1 (very poor) to 5 (ideal) for each dimension. If the answer is wrong, then the accuracy score must be 1."""
    judge = structured(llm or judge_llm(), AnswerEval)
    return await judge.ainvoke([("system", JUDGE_SYSTEM), ("human", prompt)])


async def evaluate_answer(
    assistant: Assistant,
    test: TestQuestion,
    settings: Retrieval | None = None,
    trace_sink: list | None = None,
) -> AnswerResult:
    """
    Answer one test question with the full pipeline, then have the judge grade it. With
    `trace_sink`, a retrieval trace is appended (recorded after the latency is measured).
    """
    trace = _new_trace(test.question) if trace_sink is not None else None
    started = time.perf_counter()
    try:
        traced = {"trace": trace} if trace is not None else {}
        turn = await assistant.answer_question(test.question, [], settings, **traced)
        context = judge_context(turn, assistant.profile.content.sections)
        # Timed before the judge runs: this is what a user waits for, not the grading.
        latency_ms = round((time.perf_counter() - started) * 1000)
        if trace is not None:
            await _complete_trace(trace, assistant.retriever)
            trace_sink.append(trace)
            trace = None  # recorded; a later judge error must not record it twice
        evaluation = await _judge(test, turn.answer, context)
        sources = [source.url for source in turn.sources if source.url]
        result = AnswerResult(
            evaluation=evaluation,
            answer=turn.answer,
            outcome=turn.outcome,
            sources=sources,
            latency_ms=latency_ms,
        )
        if test.expected_urls and not test.unanswerable:
            result.citation_hit = any(url_matches(url, test.expected_urls) for url in sources)
        result.passed = (
            evaluation.accuracy >= ANSWER_PASS_SCORE
            and evaluation.groundedness >= ANSWER_PASS_SCORE
        )
        result.reason = _answer_reason(test, result)
        return result
    except Exception as error:  # noqa: BLE001 - one failed test must not end the run
        if trace is not None:  # failed before the trace was complete: keep what it has
            trace.fail(error)
            trace_sink.append(trace)
        message = f"{type(error).__name__}: {str(error)[:300]}"
        return AnswerResult(error=message, reason=f"error: {message}")


def judge_context(turn: TurnResult, sections: Sequence[ContentSection] = ()) -> str:
    """
    The excerpts the answer was written from, as the judge reads them: the same labelled
    dates, date legend and (for recency questions) shortened excerpts the answering model
    saw. Without them a correct "published on October 8, 2026" would look invented. The
    same holds for the offerings' status lines, quoted from the company's own pages.
    """
    recency = turn.retrieval.recency if turn.retrieval else None
    offerings = turn.retrieval.offerings if turn.retrieval else None
    parts = context_notes(turn.used_chunks, recency, offerings)
    for number, chunk in enumerate(turn.used_chunks, 1):
        parts.append(
            format_excerpt(
                number,
                chunk,
                recency,
                sections,
                with_source=False,
                max_text=2000,
                offerings=offerings,
            )
        )
    return "\n\n".join(parts)


def _answer_reason(test: TestQuestion, result: AnswerResult) -> str:
    if result.passed:
        return ""
    evaluation = result.evaluation
    reasons = []
    if not test.unanswerable and result.outcome == "no_answer":
        reasons.append("refused although the site has the answer")
    if evaluation and evaluation.accuracy < ANSWER_PASS_SCORE:
        reasons.append(f"accuracy {evaluation.accuracy:g}")
    if evaluation and evaluation.groundedness < ANSWER_PASS_SCORE:
        reasons.append(f"groundedness {evaluation.groundedness:g}")
    return "; ".join(reasons)


def summarize_answers(rows: list[tuple[TestQuestion, AnswerResult]]) -> dict:
    graded = [r.evaluation for _, r in rows if r.evaluation is not None]
    answerable = [(t, r) for t, r in rows if not t.unanswerable and r.evaluation is not None]
    unanswerable = [(t, r) for t, r in rows if t.unanswerable and r.evaluation is not None]
    cited = [r for _, r in answerable if r.citation_hit is not None]
    return {
        "tests": len(rows),
        "graded": len(graded),
        "errors": len(rows) - len(graded),
        "pass_rate": 100.0 * mean([1.0 if r.passed else 0.0 for _, r in rows]),
        "accuracy": mean([e.accuracy for e in graded]) if graded else None,
        "completeness": mean([e.completeness for e in graded]) if graded else None,
        "relevance": mean([e.relevance for e in graded]) if graded else None,
        "groundedness": mean([e.groundedness for e in graded]) if graded else None,
        # Did a citation point at a page that actually answers the question?
        "citation_hit_rate": 100.0 * mean([1.0 if r.citation_hit else 0.0 for r in cited])
        if cited
        else None,
        # Unanswerable questions the pipeline refused outright (no LLM answer at all).
        "refusal_accuracy": 100.0
        * mean([1.0 if r.outcome == "no_answer" else 0.0 for _, r in unanswerable])
        if unanswerable
        else None,
        # Answerable questions the pipeline wrongly refused.
        "false_refusal_rate": 100.0
        * mean([1.0 if r.outcome == "no_answer" else 0.0 for _, r in answerable])
        if answerable
        else None,
        **_latency([r.latency_ms for _, r in rows if r.evaluation is not None]),
    }


# --- Running many tests concurrently ---------------------------------------------------


async def run_concurrently(
    tests: list[TestQuestion],
    evaluate: Callable[[TestQuestion], Awaitable[T]],
    concurrency: int = 4,
) -> AsyncIterator[tuple[TestQuestion, T, float]]:
    """
    Evaluate tests a few at a time and yield (test, result, progress 0..1) as each
    finishes - so a dashboard can show progress, and rate limits are respected.
    """
    slots = asyncio.Semaphore(concurrency)

    async def one(test: TestQuestion) -> tuple[TestQuestion, T]:
        async with slots:
            return test, await evaluate(test)

    tasks = [asyncio.create_task(one(test)) for test in tests]
    try:
        for done, finished in enumerate(asyncio.as_completed(tasks), start=1):
            test, result = await finished
            yield test, result, done / len(tests)
    finally:
        for task in tasks:
            task.cancel()


# --- Saving and loading runs ----------------------------------------------------------------


def dataset_fingerprint(tests: list[TestQuestion]) -> str:
    """A short hash of the test questions: two runs are only comparable if it matches."""
    canonical = sorted(t.model_dump_json() for t in tests)
    return hashlib.sha256("\n".join(canonical).encode("utf-8")).hexdigest()[:12]


def summarize_by_category(kind: str, rows: list[tuple[TestQuestion, BaseModel]]) -> dict:
    """The same summary, per category - an average can hide one category collapsing."""
    groups: dict[str, list] = defaultdict(list)
    for test, result in rows:
        groups[test.category].append((test, result))
    summarize = summarize_retrieval if kind == "retrieval" else summarize_answers
    return {category: summarize(group) for category, group in sorted(groups.items())}


def save_run(
    kind: str,
    summary: dict,
    rows: list[tuple[TestQuestion, BaseModel]],
    settings: Retrieval,
    label: str = "",
    corpus: dict | None = None,
    concurrency: int | None = None,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{stamp}-{kind}.json"
    environment = get_settings()
    tests = [t for t, _ in rows]
    payload = {
        "kind": kind,
        "label": label,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "settings": settings.model_dump(),
        # What else could change the numbers - recorded so a comparison can warn.
        "models": {
            "answer": environment.llm_model,
            "utility": environment.utility_model,
            "judge": environment.judge_model,
            "embedding": environment.embedding_model,
        },
        "dataset": {"tests": len(tests), "fingerprint": dataset_fingerprint(tests)},
        "corpus": corpus or {},
        # Questions evaluated in parallel: latency under 4 concurrent requests is not
        # latency under 1, so this must match for latency numbers to be comparable.
        "concurrency": {"parallel_questions": concurrency} if concurrency else {},
        "summary": summary,
        "categories": summarize_by_category(kind, rows),
        "results": [{"test": t.model_dump(), "result": r.model_dump()} for t, r in rows],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_runs(kind: str | None = None) -> list[dict]:
    """All saved runs, newest first (without the per-test rows, which can be large)."""
    runs = []
    for path in sorted(RESULTS_DIR.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if kind is None or data.get("kind") == kind:
            data.pop("results", None)
            data["file"] = path.name
            runs.append(data)
    return runs
