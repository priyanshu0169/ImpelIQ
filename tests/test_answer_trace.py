"""
Offline tests for answer-generation tracing (RetrievalTrace.generation): lifecycle status,
failure stage and category, monotonic timings, usage, and that tracing never changes the
answer, the events or the number of model calls.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import shopsage.llm as llm_module
import shopsage.rag.assistant as assistant_module
from shopsage.conversation.store import MemoryConversationStore
from shopsage.evaluation.evaluator import evaluate_answer
from shopsage.evaluation.test_data import TestQuestion
from shopsage.rag.assistant import Assistant, TurnResult
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.rag.trace import RetrievalTrace, error_category
from shopsage.ui import trace_tab
from tests.test_retrieval_trace import PROFILE, QUESTION, SITE, settings_for, store  # noqa: F401


class StreamingFake(BaseChatModel):
    """A streaming chat model with scripted chunks, usage, failures and delays (no network)."""

    pieces: list[str] = ["Cloud migration ", "reduces hosting ", "costs."]
    fail_at: int | None = None  # raise before yielding chunk number `fail_at`
    error: Any = None
    usage: dict | None = None
    delay: float = 0.0
    model_name: str = "stream-fake"
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "stream-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="".join(self.pieces)))]
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append("astream")
        for index, piece in enumerate(self.pieces):
            if self.fail_at == index:
                raise self.error
            if self.delay:
                await asyncio.sleep(self.delay)
            last = index == len(self.pieces) - 1
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=piece,
                    response_metadata={"finish_reason": "stop"} if last else {},
                    usage_metadata=self.usage if last else None,
                )
            )
        if self.fail_at is not None and self.fail_at >= len(self.pieces):
            raise self.error


@pytest.fixture
def model(monkeypatch):
    fake = StreamingFake(calls=[])
    monkeypatch.setattr(assistant_module, "answer_llm", lambda: fake)
    return fake


def assistant_for(store) -> Assistant:  # noqa: F811
    return Assistant(PROFILE, AdvancedRetriever(store, PROFILE), MemoryConversationStore(3600, 20))


async def run_turn(assistant, question=QUESTION, trace=None, settings=None):
    result, events = TurnResult(), []
    async for event in assistant.stream_turn(
        question, [], settings or settings_for(top_k=4, max_per_source=2), result, trace=trace
    ):
        events.append(event)
    return result, events


# --- Behaviour is unchanged -------------------------------------------------------------------


async def test_tracing_does_not_change_the_answer_events_or_model_calls(store, model):  # noqa: F811
    model.usage = {"input_tokens": 812, "output_tokens": 9, "total_tokens": 821}
    model.pieces = ["Zq7-answer-marker ", "is never ", "stored."]
    assistant = assistant_for(store)
    plain, plain_events = await run_turn(assistant)
    plain_calls = len(model.calls)
    trace = RetrievalTrace(QUESTION, source="test")
    traced, traced_events = await run_turn(assistant, trace=trace)
    assert traced_events == plain_events
    assert (traced.answer, traced.sources, traced.finish_reason) == (
        plain.answer,
        plain.sources,
        plain.finish_reason,
    )
    assert len(model.calls) == 2 * plain_calls

    gen = trace.to_dict()["generation"]
    assert gen["status"] == "completed" and gen["model_called"] and gen["model"] == "stream-fake"
    assert gen["result"] == "model answer" and gen["empty_output"] is False
    assert gen["content_chunks"] == 3 and gen["answer_chars"] == len("".join(model.pieces))
    assert gen["finish_reason"] == "stop" and gen["returned_to_caller"] is True
    usage = gen["usage"]
    assert usage["measurement"] == "reported" and usage["source"].startswith("provider")
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (812, 9, 821)
    assert usage["cached_input_tokens"] is None  # not reported, not zero
    assert gen["failure_stage"] is None and gen["partial_answer"] is False
    assert "Zq7-answer-marker" not in str(trace.to_dict())  # the answer text is never stored


async def test_untraced_turn_needs_no_trace(store, model):  # noqa: F811
    result, events = await run_turn(assistant_for(store))
    assert result.answer and events[-1]["type"] == "delta"


# --- Timings ---------------------------------------------------------------------------------


async def test_timings_are_monotonic_ordered_and_exclude_channel_rerun(store, model):  # noqa: F811
    model.delay = 0.02
    trace = RetrievalTrace(QUESTION, source="test")
    await run_turn(assistant_for(store), trace=trace)
    timings = trace.to_dict()["generation"]["timings_ms"]
    for key in (
        "retrieval_ms", "context_ms", "prompt_ms", "model_request_start_ms", "ttft_ms",
        "generation_ms", "first_answer_event_ms", "final_event_ms", "total_ms",
    ):  # fmt: skip
        assert key in timings and timings[key] >= 0
    assert timings["ttft_ms"] >= 15  # the first chunk waited ~20 ms after the model request
    assert timings["ttft_ms"] <= timings["generation_ms"]
    assert timings["retrieval_ms"] <= timings["model_request_start_ms"]
    assert timings["model_request_start_ms"] + timings["generation_ms"] <= timings["total_ms"] + 1
    assert timings["final_event_ms"] <= timings["total_ms"]

    await trace.record_channels(store, SITE)  # post-turn reconstruction
    assert trace.to_dict()["generation"]["timings_ms"] == timings


# --- Outcomes that are not a plain success ------------------------------------------------------


async def test_empty_model_output_is_not_a_successful_answer(store, model):  # noqa: F811
    model.pieces = [""]
    trace = RetrievalTrace(QUESTION, source="test")
    result, _ = await run_turn(assistant_for(store), trace=trace)
    gen = trace.to_dict()["generation"]
    assert result.answer == PROFILE.render(PROFILE.prompts.no_answer_message)
    assert gen["status"] == "completed" and gen["empty_output"] is True
    assert gen["result"].startswith("empty model output") and gen["answer_chars"] == 0
    assert "ttft_ms" not in gen["timings_ms"]  # no content ever arrived


async def test_no_relevant_context_means_model_not_started(store, model):  # noqa: F811
    trace = RetrievalTrace("zebra quantum xylophone", source="test")
    result, events = await run_turn(assistant_for(store), "zebra quantum xylophone", trace=trace)
    gen = trace.to_dict()["generation"]
    assert result.outcome == "no_answer" and model.calls == []
    assert gen["status"] == "not_started" and gen["model_called"] is False
    assert gen["result"].startswith("no-answer message") and gen["returned_to_caller"] is True
    assert "first_answer_event_ms" in gen["timings_ms"] and "ttft_ms" not in gen["timings_ms"]


async def test_small_talk_calls_the_model_without_retrieval(store, model):  # noqa: F811
    trace = RetrievalTrace("hi", source="test")
    result, _ = await run_turn(assistant_for(store), "hi", trace=trace)
    gen = trace.to_dict()["generation"]
    assert result.outcome == "conversational" and gen["status"] == "completed"
    assert "retrieval_ms" not in gen["timings_ms"] and "prompt_ms" in gen["timings_ms"]


# --- Failures, cancellation, interruption ----------------------------------------------------------


async def test_retrieval_failure_is_attributed_to_retrieval(store, model, monkeypatch):  # noqa: F811
    async def broken(texts):
        raise ConnectionError("gateway unreachable")

    monkeypatch.setattr(llm_module.embeddings(), "aembed_documents", broken)
    trace = RetrievalTrace(QUESTION, source="test")
    with pytest.raises(ConnectionError):
        await run_turn(assistant_for(store), trace=trace)
    gen = trace.to_dict()["generation"]
    assert gen["status"] == "failed" and gen["failure_stage"] == "retrieval"
    assert gen["error_category"] == "connection" and gen["model_called"] is False
    assert gen["returned_to_caller"] is False and model.calls == []


async def test_generation_failure_before_the_first_token(store, model):  # noqa: F811
    class BadRequestError(Exception):  # named like the gateway client's error
        pass

    model.fail_at, model.error = 0, BadRequestError("Budget has been exceeded")
    trace = RetrievalTrace(QUESTION, source="test")
    with pytest.raises(BadRequestError):
        await run_turn(assistant_for(store), trace=trace)
    gen = trace.to_dict()["generation"]
    assert gen["status"] == "failed" and gen["failure_stage"] == "generation"
    assert gen["error_category"] == "bad_request" and gen["partial_answer"] is False
    assert "generation_ms" in gen["timings_ms"] and "ttft_ms" not in gen["timings_ms"]


async def test_failure_mid_stream_keeps_a_partial_answer_flag(store, model):  # noqa: F811
    model.fail_at, model.error = 2, TimeoutError("read timed out")
    trace = RetrievalTrace(QUESTION, source="test")
    with pytest.raises(TimeoutError):
        await run_turn(assistant_for(store), trace=trace)
    gen = trace.to_dict()["generation"]
    assert gen["status"] == "failed" and gen["failure_stage"] == "streaming"
    assert gen["error_category"] == "timeout" and gen["partial_answer"] is True
    assert gen["content_chunks"] == 2 and gen["answer_chars"] > 0


async def test_cancelled_turn(store, model):  # noqa: F811
    model.delay = 0.2
    trace = RetrievalTrace(QUESTION, source="test")
    first_delta = asyncio.Event()

    async def consume():
        async for event in assistant_for(store).stream_turn(
            QUESTION, [], settings_for(), TurnResult(), trace=trace
        ):
            if event["type"] == "delta":
                first_delta.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(first_delta.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gen = trace.to_dict()["generation"]
    assert gen["status"] == "cancelled" and gen["error_category"] == "cancelled"
    assert gen["failure_stage"] == "streaming" and gen["partial_answer"] is True
    assert gen["returned_to_caller"] is False


async def test_interrupted_turn(store, model):  # noqa: F811
    trace = RetrievalTrace(QUESTION, source="test")
    stream = assistant_for(store).stream_turn(
        QUESTION, [], settings_for(), TurnResult(), trace=trace
    )
    async for event in stream:
        if event["type"] == "delta":
            break  # the consumer stops reading
    await stream.aclose()
    gen = trace.to_dict()["generation"]
    assert gen["status"] == "interrupted" and gen["failure_stage"] == "streaming"
    assert gen["returned_to_caller"] is False


def test_error_categories_come_from_the_type_only():
    class RateLimitError(Exception):
        pass

    class APITimeoutError(Exception):
        pass

    assert error_category(RateLimitError("anything")) == "rate_limited"
    assert error_category(APITimeoutError("x")) == "timeout"
    assert error_category(asyncio.CancelledError()) == "cancelled"
    assert error_category(GeneratorExit()) == "interrupted"
    assert error_category(ValueError("Budget has been exceeded")) == "other"


# --- Evaluation and older traces -------------------------------------------------------------------


async def test_evaluation_records_generation_without_changing_results(store, model):  # noqa: F811
    assistant = assistant_for(store)
    test = TestQuestion(question=QUESTION, reference_answer="Pay only for what you use.")
    plain = await evaluate_answer(assistant, test, settings_for())
    sink: list = []
    traced = await evaluate_answer(assistant, test, settings_for(), trace_sink=sink)
    assert plain.model_dump(exclude={"latency_ms"}) == traced.model_dump(exclude={"latency_ms"})
    gen = sink[0].to_dict()["generation"]
    assert gen["status"] == "completed" and gen["returned_to_caller"] is True


def test_traces_without_a_generation_record_still_render():
    old = {"question": "What is FinOps?", "trace_version": 1, "status": "complete"}
    assert "What is FinOps?" in trace_tab.trace_html(old)
