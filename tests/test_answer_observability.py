"""
Offline tests for Phase 3 answer observability: provider-reported token usage (never
estimated, never zero-filled), citation-to-source mapping (read-only), the model TTFT
metric, the Answer observability view and trace persistence/back-compatibility.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import shopsage.rag.assistant as assistant_module
from shopsage import metrics
from shopsage.conversation.store import MemoryConversationStore
from shopsage.evaluation import trace_store
from shopsage.rag.assistant import Assistant, TurnResult
from shopsage.rag.citations import (
    MAX_RECORDED_CITATIONS,
    extract_citations,
    map_citations,
    normalize_url,
)
from shopsage.rag.models import RetrievedChunk, Source
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.rag.trace import TRACE_VERSION, RetrievalTrace
from shopsage.ui import answer_tab, trace_tab
from tests.test_retrieval_trace import PROFILE, QUESTION, settings_for, store  # noqa: F401


class ScriptedStream(BaseChatModel):
    """Streams exactly the scripted chunks: (text, usage or None, finish_reason or None)."""

    script: list = []
    model_name: str = "scripted"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for text, usage, finish in self.script:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=text,
                    usage_metadata=usage,
                    response_metadata={"finish_reason": finish} if finish else {},
                )
            )


def usage(inp: int, out: int, cached: int | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}
    if cached is not None:
        data["input_token_details"] = {"cache_read": cached}
    return data


def use_model(monkeypatch, script) -> ScriptedStream:
    model = ScriptedStream(script=script)
    monkeypatch.setattr(assistant_module, "answer_llm", lambda: model)
    return model


async def traced_turn(store, question=QUESTION, settings=None):  # noqa: F811
    assistant = Assistant(
        PROFILE, AdvancedRetriever(store, PROFILE), MemoryConversationStore(3600, 20)
    )
    trace = RetrievalTrace(question, source="test")
    result, events = TurnResult(), []
    async for event in assistant.stream_turn(
        question, [], settings or settings_for(top_k=4, max_per_source=2), result, trace=trace
    ):
        events.append(event)
    return trace, result, events, assistant


# --- Phase 1 C: token usage ----------------------------------------------------------------------


async def test_reported_usage_with_cached_tokens(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("An answer.", usage(900, 12, cached=512), "stop")])
    trace, *_ = await traced_turn(store)
    u = trace.to_dict()["generation"]["usage"]
    assert u["measurement"] == "reported" and u["source"].startswith("provider usage_metadata")
    assert (u["input_tokens"], u["output_tokens"], u["total_tokens"], u["cached_input_tokens"]) == (
        900,
        12,
        912,
        512,
    )


async def test_missing_usage_is_unavailable_not_zero(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("An answer.", None, "stop")])
    trace, *_ = await traced_turn(store)
    data = trace.to_dict()
    u = data["generation"]["usage"]
    assert u["measurement"] == "unavailable" and "did not report" in u["source"]
    assert all(
        u[k] is None
        for k in ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens")
    )
    html = answer_tab.answer_html(data)
    assert (
        "Unavailable" in html
        and ">0<" not in html.split("C. Token usage")[1].split("D. Citation")[0]
    )


async def test_usage_only_final_chunk_is_kept(store, monkeypatch):  # noqa: F811
    use_model(
        monkeypatch,
        [("Part one, ", None, None), ("part two.", None, "stop"), ("", usage(700, 20), None)],
    )
    trace, result, events, _ = await traced_turn(store)
    gen = trace.to_dict()["generation"]
    assert gen["status"] == "completed" and gen["content_chunks"] == 2  # usage chunk has no text
    assert gen["usage"]["measurement"] == "reported" and gen["usage"]["input_tokens"] == 700
    assert gen["finish_reason"] == "stop" and result.answer == "Part one, part two."
    assert [e["text"] for e in events if e["type"] == "delta"] == ["Part one, ", "part two."]


async def test_usage_across_several_chunks_is_summed(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("A", usage(600, 0), None), ("B", usage(0, 7), "stop")])
    trace, *_ = await traced_turn(store)
    u = trace.to_dict()["generation"]["usage"]
    assert (u["input_tokens"], u["output_tokens"], u["total_tokens"], u["usage_chunks"]) == (
        600,
        7,
        607,
        2,
    )


async def test_no_model_call_means_usage_unavailable(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("never", usage(1, 1), "stop")])
    trace, result, *_ = await traced_turn(store, "zebra quantum xylophone")
    u = trace.to_dict()["generation"]["usage"]
    assert result.outcome == "no_answer" and u["measurement"] == "unavailable"
    assert "not called" in u["source"]


# --- Phase 1 D: citation mapping (pure) --------------------------------------------------------------


def chunk(cid, doc, url, text="text", content_type="page", title=None) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid, document_id=doc, url=url, text=text, title=title or doc, content_type=content_type
    )


USED = [
    chunk("c1", "d-cloud", "https://acme-learning.example/services/cloud", title="Cloud"),
    chunk("c2", "d-cloud", "https://acme-learning.example/services/cloud", title="Cloud"),
    chunk("c3", "d-finops", "https://acme-learning.example/services/finops", title="FinOps",
          text="See https://acme-learning.example/blog/finops-guide for the guide."),
    chunk("c4", "d-nav", None, content_type="navigation",
          text="Menu: https://acme-learning.example/careers and https://acme-learning.example/blog/finops-guide"),
    chunk("c5", "d-ceo", "https://acme-learning.example/about-us/leadership", title="Leadership"),
]  # fmt: skip
SHOWN = [
    Source(title="Cloud", url="https://acme-learning.example/services/cloud"),
    Source(title="FinOps", url="https://acme-learning.example/services/finops"),
]


def by_url(mapping, url):
    return next(c for c in mapping["citations"] if c.get("url") == url)


def test_markdown_link_to_a_context_page_is_resolved_page_level():
    answer = "Read about it [here](http://www.acme-learning.example/services/cloud/)."
    original = str(answer)
    m = map_citations(answer, USED, SHOWN)
    c = m["citations"][0]
    assert c["status"] == "resolved" and c["mapping"].startswith("page")
    assert c["document_ids"] == ["d-cloud"] and c["chunk_ids"] == [
        "c1",
        "c2",
    ]  # page-level, not one chunk
    assert c["in_final_context"] is True and answer == original
    cloud = next(s for s in m["available_sources"] if s["key"] == normalize_url(USED[0].url))
    assert cloud["status"] == "cited" and cloud["excerpt_numbers"] == [1, 2]


def test_numbered_markers_resolve_to_the_excerpt_chunk():
    m = map_citations(
        "Costs fall [3] and [9]. See [1](https://acme-learning.example/services/cloud).", USED, SHOWN
    )
    markers = [c for c in m["citations"] if c["kind"] == "numbered marker"]
    assert [c["marker"] for c in markers] == ["[3]", "[9]"]  # "[1](...)" is a link, not a marker
    assert markers[0]["status"] == "resolved" and markers[0]["chunk_ids"] == ["c3"]
    assert markers[0]["mapping"].startswith("chunk")
    assert markers[1]["status"] == "unresolved" and "no excerpt [9]" in markers[1]["note"]


def test_unknown_contact_and_excerpt_text_links():
    answer = (
        "Contact [us](https://acme-learning.example/contact). Pricing [here](https://example.com/prices). "
        "Guide: <https://acme-learning.example/blog/finops-guide>. Careers: https://acme-learning.example/careers."
    )
    m = map_citations(answer, USED, SHOWN, contact_url="https://acme-learning.example/contact/")
    assert by_url(m, "https://acme-learning.example/contact")["mapping"].startswith("contact page")
    unknown = by_url(m, "https://example.com/prices")
    assert unknown["status"] == "unresolved" and unknown["document_ids"] == []
    guide = by_url(m, "https://acme-learning.example/blog/finops-guide")
    assert guide["status"] == "ambiguous" and sorted(guide["document_ids"]) == ["d-finops", "d-nav"]
    careers = by_url(m, "https://acme-learning.example/careers")  # bare URL, trailing "." stripped
    assert careers["status"] == "resolved" and careers["chunk_ids"] == ["c4"]
    assert careers["mapping"].startswith("chunk (link appears in excerpt text)")
    # None of these makes a context page "cited".
    assert m["summary"]["cited_sources"] == 0


def test_two_documents_with_the_same_address_are_ambiguous():
    used = [
        chunk("a", "d1", "https://acme-learning.example/x"),
        chunk("b", "d2", "https://www.acme-learning.example/x/"),
    ]
    m = map_citations("[x](https://acme-learning.example/x)", used)
    assert m["citations"][0]["status"] == "ambiguous"


def test_summary_counts_and_uncited_sources():
    m = map_citations("Only [cloud](https://acme-learning.example/services/cloud).", USED, SHOWN)
    s = m["summary"]
    assert (
        s["available_sources"] == 4 and s["cited_sources"] == 1 and s["available_but_uncited"] == 3
    )
    assert (
        s["shown_to_visitor"] == 2
        and s["shown_but_not_cited"] == 1
        and s["cited_but_not_shown"] == 0
    )
    assert s["resolved"] == 1 and s["unresolved"] == s["ambiguous"] == 0
    statuses = {src["key"]: src["status"] for src in m["available_sources"]}
    assert list(statuses.values()).count("not_present") == 3


def test_no_citations_and_bounded_records():
    assert map_citations("No links here.", USED, SHOWN)["summary"]["citations"] == 0
    many = " ".join(f"[l{i}](https://example.com/{i})" for i in range(MAX_RECORDED_CITATIONS + 10))
    m = map_citations(many, USED)
    assert len(m["citations"]) == MAX_RECORDED_CITATIONS and m["truncated"] is True
    long_url = "https://example.com/" + "a" * 2000
    assert len(extract_citations(f"[x]({long_url})")[0]["url"]) == 500


# --- Integration: the turn records citations without changing anything ------------------------------


async def test_turn_records_citations_and_answer_is_unchanged(store, monkeypatch):  # noqa: F811
    use_model(
        monkeypatch,
        [
            (
                "See [cloud](https://x.test/services/cloud) and [x](https://nowhere.test/a).",
                None,
                "stop",
            )
        ],
    )
    trace, result, events, _ = await traced_turn(store)
    assert (
        result.answer
        == "See [cloud](https://x.test/services/cloud) and [x](https://nowhere.test/a)."
    )
    assert events[-1]["text"] == result.answer
    c = trace.to_dict()["citations"]
    assert c["status"] == "recorded" and c["summary"]["citations"] == 2
    statuses = {x["url"]: x["status"] for x in c["citations"]}
    assert statuses["https://nowhere.test/a"] == "unresolved"
    assert "See [cloud]" not in json.dumps(trace.to_dict())  # the answer text is not stored


async def test_citation_mapping_errors_never_break_the_turn(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("An answer [x](https://x.test/a).", None, "stop")])

    def broken(*args, **kwargs):
        raise RuntimeError("mapping bug")

    monkeypatch.setattr(assistant_module, "map_citations", broken)
    trace, result, *_ = await traced_turn(store)
    assert result.answer == "An answer [x](https://x.test/a)."
    assert trace.to_dict()["citations"]["status"] == "not recorded (RuntimeError)"


async def test_empty_output_has_no_citations(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("", None, "stop")])
    trace, *_ = await traced_turn(store)
    assert trace.to_dict()["citations"]["status"].startswith("not applicable")


# --- Phase 3: model TTFT metric ------------------------------------------------------------------------


def ttft_count() -> float:
    return (
        metrics.REGISTRY.get_sample_value("assistant_model_time_to_first_token_seconds_count")
        or 0.0
    )


async def test_model_ttft_metric_observed_once_per_model_answer(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("A", None, None), ("B", None, "stop")])
    before = ttft_count()
    assistant = Assistant(
        PROFILE, AdvancedRetriever(store, PROFILE), MemoryConversationStore(3600, 20)
    )
    async for _ in assistant.stream_turn(QUESTION, [], settings_for(), TurnResult()):  # untraced
        pass
    assert ttft_count() == before + 1
    async for _ in assistant.stream_turn(
        "zebra quantum xylophone", [], settings_for(), TurnResult()
    ):
        pass  # no model call: not observed
    assert ttft_count() == before + 1
    # The existing, broader metric keeps its name (and is still registered).
    names = {m.name for m in metrics.REGISTRY.collect()}
    assert {
        "assistant_time_to_first_token_seconds",
        "assistant_model_time_to_first_token_seconds",
    } <= names
    labels = [
        s.labels
        for m in metrics.REGISTRY.collect()
        if m.name == "assistant_model_time_to_first_token_seconds"
        for s in m.samples
    ]
    assert all(set(label) <= {"le"} for label in labels)  # no labels beyond histogram buckets


# --- Phase 2: the Answer observability view ----------------------------------------------------------


async def test_answer_view_sections_and_failure(store, monkeypatch):  # noqa: F811
    use_model(monkeypatch, [("Answer [c](https://x.test/services/cloud).", usage(500, 9), "stop")])
    trace, *_ = await traced_turn(store)
    html = answer_tab.answer_html(trace.to_dict())
    for section in (
        "A. Answer summary",
        "B. Timing breakdown",
        "C. Token usage",
        "D. Citation observability",
        "E. Failure diagnostics",
        "F. Retrieval trace",
    ):
        assert section in html
    assert (
        "not judge whether a citation" in html
        and "Model TTFT" in html
        and "First answer event" in html
    )
    failed = {
        "question": "q",
        "trace_version": 3,
        "generation": {
            "status": "failed",
            "failure_stage": "streaming",
            "error_category": "timeout",
            "model_called": True,
            "partial_answer": True,
            "returned_to_caller": False,
            "timings_ms": {},
            "usage": {"measurement": "unavailable", "source": "x"},
        },
    }
    html = answer_tab.answer_html(failed)
    assert "streaming" in html and "timeout" in html and "Unavailable" in html


def test_older_traces_stay_readable():
    v1 = {"question": "What is FinOps?", "trace_version": 1}
    assert answer_tab.NOT_RECORDED_QUERY in answer_tab.answer_html(v1)
    retrieval_only = {"question": "What is FinOps?", "trace_version": 3, "generation": None}
    assert answer_tab.RETRIEVAL_ONLY in answer_tab.answer_html(retrieval_only)
    v2 = {
        "question": "q",
        "trace_version": 2,
        "generation": {
            "status": "completed",
            "model_called": True,
            "usage": {"input_tokens": 5},
            "timings_ms": {"ttft_ms": 3},
        },
    }
    html = answer_tab.answer_html(v2)
    assert (
        "Token usage was not recorded" in html and "Citation observability was not recorded" in html
    )
    assert "<script>" not in answer_tab.answer_html(
        {"question": "<script>x</script>", "trace_version": 1}
    )


def test_run_without_traces_says_not_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_store, "trace_dir", lambda: tmp_path)
    choices, note, html = answer_tab.run_view("run:20261112-155317-answers.json")
    assert choices == [] and answer_tab.NOT_RECORDED_RUN in html


async def test_answer_and_retrieval_views_link_by_run_and_question(store, monkeypatch, tmp_path):  # noqa: F811
    use_model(monkeypatch, [("An answer.", None, "stop")])
    trace, *_ = await traced_turn(store)
    trace.finish()
    monkeypatch.setattr(trace_store, "trace_dir", lambda: tmp_path)
    path = trace_store.save_traces(tmp_path / "20261201-120000-answers.json", [trace], tmp_path)
    option = f"file:{path.name}"
    choices, _, html = answer_tab.run_view(option)
    assert choices and trace.trace_id in html
    source, run, question, message, view = trace_tab.open_trace(
        trace_tab.RUNS_SOURCE, option, 0, trace_tab.SessionTraces()
    )
    assert run["value"] == option and question["value"] == 0 and trace.question in view


# --- Phase 4: persistence and compatibility ----------------------------------------------------------


async def test_version_3_trace_round_trips_and_stays_bounded(store, monkeypatch, tmp_path):  # noqa: F811
    use_model(
        monkeypatch, [("An answer [c](https://x.test/services/cloud).", usage(10, 2), "stop")]
    )
    trace, *_ = await traced_turn(store)
    trace.finish()
    path = trace_store.save_traces(tmp_path / "20261201-130000-answers.json", [trace], tmp_path)
    loaded, skipped = trace_store.load_traces(path)
    data = loaded[0]
    assert skipped == 0 and data["trace_version"] == TRACE_VERSION == 3
    assert data["generation"]["usage"]["measurement"] == "reported"
    assert data["citations"]["status"] == "recorded"
    assert all(len(meta.get("snippet", "")) <= 160 for meta in data["candidates"].values())
    with pytest.raises(FileExistsError):
        trace_store.save_traces(tmp_path / "20261201-130000-answers.json", [trace], tmp_path)
