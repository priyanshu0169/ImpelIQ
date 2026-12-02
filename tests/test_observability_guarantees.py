"""
Phase 5 guarantees for answer observability: tracing never changes behaviour, never calls
models or embeddings more often, never writes to Qdrant, keeps older traces readable,
stores no sensitive error text, and the dashboard keeps every tab.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import shopsage.rag.assistant as assistant_module
from shopsage import metrics
from shopsage.conversation.store import MemoryConversationStore
from shopsage.evaluation import run_catalog, trace_store
from shopsage.evaluation.evaluator import RESULTS_DIR
from shopsage.rag.assistant import Assistant, TurnResult
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.rag.trace import RetrievalTrace, safe_error_text
from shopsage.ui import answer_tab, trace_tab
from tests.test_retrieval_trace import (  # noqa: F401
    PROFILE,
    QUESTION,
    counters,
    forbid_writes,
    settings_for,
    store,
)

ANSWER = "Hosting costs fall: see [cloud](https://x.test/services/cloud) and [blog](https://x.test/blog/cloud-cost-myths)."


class LinkingModel(BaseChatModel):
    """A streaming answer with links and provider usage on a final text-less chunk."""

    calls: list = []
    model_name: str = "linking"

    @property
    def _llm_type(self) -> str:
        return "linking"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=ANSWER))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append("answer")
        half = len(ANSWER) // 2
        for text in (ANSWER[:half], ANSWER[half:]):
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={"finish_reason": "stop"},
                usage_metadata={"input_tokens": 640, "output_tokens": 30, "total_tokens": 670},
            )
        )


@pytest.fixture
def answer_model(monkeypatch):
    model = LinkingModel(calls=[])
    monkeypatch.setattr(assistant_module, "answer_llm", lambda: model)
    return model


def assistant_for(store) -> Assistant:  # noqa: F811
    return Assistant(PROFILE, AdvancedRetriever(store, PROFILE), MemoryConversationStore(3600, 20))


async def run(assistant, trace=None, question=QUESTION):
    result, events = TurnResult(), []
    async for event in assistant.stream_turn(
        question, [], settings_for(top_k=4, max_per_source=2), result, trace=trace
    ):
        events.append(event)
    return result, events


def retrieval_snapshot(result) -> tuple:
    r = result.retrieval
    return (
        [(c.id, c.retrieval_score) for c in r.candidates],
        [(c.id, c.retrieval_score, c.rerank_score, c.text) for c in r.chunks],
        r.plan,
    )


# --- 20, 22: trace-enabled vs trace-disabled -----------------------------------------------------


async def test_trace_enabled_and_disabled_turns_are_identical(
    store,  # noqa: F811
    answer_model,
    fake_models,
    counters,  # noqa: F811
):
    assistant = assistant_for(store)

    def counts():
        return len(answer_model.calls), len(fake_models.calls), counters["embed"]

    start = counts()
    plain, plain_events = await run(assistant)
    after_plain = counts()
    trace = RetrievalTrace(QUESTION, source="test")
    traced, traced_events = await run(assistant, trace)
    after_traced = counts()

    assert traced.answer == plain.answer == ANSWER
    assert traced_events == plain_events
    assert traced.sources == plain.sources
    assert traced.finish_reason == plain.finish_reason == "stop"
    assert retrieval_snapshot(traced) == retrieval_snapshot(plain)
    assert [c.id for c in traced.used_chunks] == [c.id for c in plain.used_chunks]
    # Same number of answer-model, utility-model and embedding calls per turn.
    per_plain = [a - b for a, b in zip(after_plain, start, strict=True)]
    per_traced = [a - b for a, b in zip(after_traced, after_plain, strict=True)]
    assert per_traced == per_plain and per_plain[0] == 1
    # The post-turn channel re-run adds no model or embedding call either.
    await trace.record_channels(store, PROFILE.identity.site_id)
    assert counts() == after_traced


# --- 23: no Qdrant writes ----------------------------------------------------------------------------


async def test_full_traced_turn_never_writes_to_qdrant(store, answer_model, monkeypatch):  # noqa: F811
    forbid_writes(monkeypatch, store)
    trace = RetrievalTrace(QUESTION, source="test")
    result, _ = await run(assistant_for(store), trace)
    await trace.record_channels(store, PROFILE.identity.site_id)
    data = trace.to_dict()
    assert result.answer == ANSWER and data["generation"]["status"] == "completed"
    assert data["citations"]["status"] == "recorded"


# --- 24: retrieval tracing unchanged by answer tracing -------------------------------------------------


async def test_retrieval_trace_is_the_same_with_answer_tracing(store, answer_model):  # noqa: F811
    keys = ("planning", "searches", "fusion", "rerank", "stages", "exclusions", "final")
    retriever_only = RetrievalTrace(QUESTION, source="test")
    await AdvancedRetriever(store, PROFILE).retrieve(
        QUESTION, settings=settings_for(top_k=4, max_per_source=2), trace=retriever_only
    )
    turn = RetrievalTrace(QUESTION, source="test")
    await run(assistant_for(store), turn)
    a, b = retriever_only.to_dict(), turn.to_dict()
    for key in keys:
        assert a[key] == b[key], key


# --- 4, 1, 2: usage is reported or unavailable, never estimated ------------------------------------------


async def test_usage_is_never_estimated(store, answer_model, monkeypatch):  # noqa: F811
    trace = RetrievalTrace(QUESTION, source="test")
    await run(assistant_for(store), trace)
    reported = trace.to_dict()["generation"]["usage"]
    assert reported["measurement"] == "reported" and reported["input_tokens"] == 640
    # A turn without any provider usage: unavailable - not estimated, not zero.
    bare = RetrievalTrace("q", source="test")
    bare.begin_turn()
    bare.generation_started("m")
    unavailable = bare.to_dict()["generation"]["usage"]
    for usage in (reported, unavailable):
        assert usage["measurement"] in {"reported", "unavailable"}
        assert "estimat" not in json.dumps(usage).lower()
    assert unavailable["input_tokens"] is None


# --- 10, 11: retrieved but not selected; selected but uncited -------------------------------------------


async def test_retrieved_not_selected_and_selected_uncited(store, answer_model):  # noqa: F811
    trace = RetrievalTrace(QUESTION, source="test")
    result, _ = await run(assistant_for(store), trace)
    data = trace.to_dict()
    used_urls = {c.url for c in result.used_chunks}
    not_selected = answer_tab.retrieved_not_selected(data)
    assert not_selected and all(page["url"] not in used_urls for page in not_selected)
    assert all(page["why"] for page in not_selected)
    sources = data["citations"]["available_sources"]
    cited = {s["url"] for s in sources if s["status"] == "cited"}
    uncited = [s for s in sources if s["status"] == "not_present"]
    assert (
        cited
        == {"https://x.test/services/cloud", "https://x.test/blog/cloud-cost-myths"} & used_urls
    )
    assert {s["url"] for s in uncited} == {
        s["url"] for s in sources
    } - cited  # selected but uncited
    html = answer_tab.answer_html(data)
    assert "Retrieved but not selected" in html and "Available but uncited" in html


# --- 17, 18, 19: historical records ------------------------------------------------------------------------


def test_version_1_and_2_trace_files_load_and_render(tmp_path):
    v1 = {"trace_version": 1, "question": "Old retrieval trace", "status": "complete", "fusion": []}
    v2 = {
        "trace_version": 2,
        "question": "Lifecycle-only trace",
        "status": "complete",
        "generation": {
            "status": "completed",
            "model_called": True,
            "usage": {"input_tokens": 3},
            "timings_ms": {"ttft_ms": 4},
        },
    }
    path = tmp_path / "20261101-000000-answers.traces.jsonl"
    path.write_text("\n".join(json.dumps(t) for t in (v1, v2)) + "\n", encoding="utf-8")
    traces, skipped = trace_store.load_traces(path)
    assert skipped == 0 and [t["trace_version"] for t in traces] == [1, 2]
    assert answer_tab.NOT_RECORDED_QUERY in answer_tab.answer_html(traces[0])
    html = answer_tab.answer_html(traces[1])
    assert (
        "Token usage was not recorded" in html and "Citation observability was not recorded" in html
    )
    for trace in traces:
        assert trace["question"] in trace_tab.trace_html(trace)


def test_historical_evaluation_runs_have_no_answer_traces(tmp_path, monkeypatch):
    if not RESULTS_DIR.exists():
        pytest.skip("no saved runs in this checkout")
    before = {p: p.read_bytes() for p in RESULTS_DIR.rglob("*.json")}
    monkeypatch.setattr(trace_store, "trace_dir", lambda: tmp_path / "none")
    for record in run_catalog.scan_runs(RESULTS_DIR):
        choices, _, html = answer_tab.run_view(f"run:{record.name}")
        assert choices == [] and answer_tab.NOT_RECORDED_RUN in html
    assert {p: p.read_bytes() for p in RESULTS_DIR.rglob("*.json")} == before
    assert not (tmp_path / "none").exists()


# --- 21: public API metrics -------------------------------------------------------------------------------


def sample(name: str) -> float:
    return metrics.REGISTRY.get_sample_value(name) or 0.0


async def test_public_chat_keeps_existing_ttft_and_creates_no_trace(
    store,  # noqa: F811
    answer_model,
    monkeypatch,  # noqa: F811
):
    def no_trace(*args, **kwargs):
        raise AssertionError("the public API must not create a trace")

    monkeypatch.setattr(assistant_module, "RetrievalTrace", no_trace)
    old_before = sample("assistant_time_to_first_token_seconds_count")
    model_before = sample("assistant_model_time_to_first_token_seconds_count")
    events = [e async for e in assistant_for(store).chat_stream(QUESTION)]
    assert events[-1]["type"] == "done" and events[-1]["reply"].answer == ANSWER
    assert (
        sample("assistant_time_to_first_token_seconds_count") == old_before + 1
    )  # unchanged metric
    assert sample("assistant_model_time_to_first_token_seconds_count") == model_before + 1


# --- 25: dashboard keeps every tab --------------------------------------------------------------------------


async def test_dashboard_keeps_every_tab(store, settings):  # noqa: F811
    from shopsage.services import Services
    from shopsage.ui.dashboard import build_dashboard

    retriever = AdvancedRetriever(store, PROFILE)
    conversations = MemoryConversationStore(3600, 20)
    services = Services(
        settings,
        PROFILE,
        store,
        retriever,
        conversations,
        Assistant(PROFILE, retriever, conversations),
    )
    config = build_dashboard(services).get_config_file()
    tabs = [c["props"].get("label", "") for c in config["components"] if c.get("type") == "tabitem"]
    for name in (
        "Overview",
        "Chat playground",
        "Retrieval evaluation",
        "Answer evaluation",
        "Runs & comparison",
        "Retrieval trace",
        "Answer observability",
        "Knowledge",
    ):
        assert any(name in tab for tab in tabs), name


# --- Phase 4: no sensitive exception details ------------------------------------------------------------------


def test_error_text_is_redacted_and_bounded():
    error = RuntimeError(
        "POST https://gateway.internal/v1/chat?key=abc failed for jane@example.com with "
        "api_key=sk-live-1234567890abcdef Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload "
        "token: tok_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 Budget has been exceeded " + "x" * 400
    )
    text = safe_error_text(error)
    for secret in ("gateway.internal", "jane@example.com", "sk-live", "eyJhbGci", "tok_ABCDEF"):
        assert secret not in text, secret
    assert text.startswith("RuntimeError: ") and "Budget has been exceeded" in text
    assert len(text) <= len("RuntimeError: ") + 200
    trace = RetrievalTrace("q", source="test")
    trace.begin_turn()
    trace.turn_failed("generation", error)
    trace.fail(error)
    data = json.dumps(trace.to_dict())
    assert "sk-live" not in data and "jane@example.com" not in data


def test_failed_v3_turn_wording_is_accurate():
    failed = {
        "question": "q",
        "trace_version": 3,
        "generation": {
            "status": "failed",
            "model_called": True,
            "returned_to_caller": False,
            "timings_ms": {},
            "usage": {"measurement": "unavailable", "source": "x"},
        },
        "citations": None,
    }
    html = answer_tab.answer_html(failed)
    assert "the turn did not deliver a complete answer" in html
    assert "every event reached the caller" not in html
    assert "Not applicable: no model answer to inspect" in html
    assert "Citation observability was not recorded" not in html
