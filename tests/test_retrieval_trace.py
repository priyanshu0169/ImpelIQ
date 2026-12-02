"""
Offline tests for retrieval tracing (rag/trace.py and its hooks): the trace records each
stage faithfully, never changes what retrieval returns, makes no extra model, embedding or
Qdrant-write calls, survives failures, and old evaluation runs still load (with an honest
"not recorded").
"""

from __future__ import annotations

import hashlib
import json

import pytest
from qdrant_client import models

import shopsage.llm as llm_module
from shopsage.conversation.store import MemoryConversationStore
from shopsage.evaluation import run_catalog, trace_store
from shopsage.evaluation.evaluator import RESULTS_DIR, evaluate_retrieval
from shopsage.evaluation.test_data import TestQuestion
from shopsage.ingestion.sparse import Bm25Encoder
from shopsage.rag.assistant import Assistant, TurnResult
from shopsage.rag.context import diversify, to_sources
from shopsage.rag.models import RetrievedChunk
from shopsage.rag.query_planner import QueryPlan
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.rag.trace import RetrievalTrace, best_ranks, channel_of, status_of
from shopsage.settings import PROJECT_ROOT
from shopsage.site_profile import load_site_profile
from shopsage.ui import trace_tab
from shopsage.vector_store import DENSE, SPARSE, KnowledgeStore, point_id

PROFILE = load_site_profile(PROJECT_ROOT / "config" / "site-profile.json")  # read-only
SITE = PROFILE.identity.site_id
QUESTION = "How does cloud migration reduce hosting costs?"

# (document, title, url, content type, chunks)
DOCS = [
    ("d-cloud", "Cloud migration services", "https://x.test/services/cloud", "page", [
        "Cloud migration moves workloads to the cloud in four steps: assess, plan, migrate and operate.",
        "Cloud migration reduces hosting costs because you pay only for the capacity you use.",
        "Our cloud migration team has moved hundreds of workloads for publishers.",
    ]),
    ("d-finops", "FinOps", "https://x.test/services/finops", "page", [
        "FinOps reduces cloud hosting costs by up to thirty percent through rightsizing.",
    ]),
    ("d-blog", "Five cloud cost myths", "https://x.test/blog/cloud-cost-myths", "blog", [
        "Hosting costs fall after migration only when idle servers are switched off.",
        "Cloud migration reduces hosting costs because you pay only for the capacity you use.",
    ]),
    ("d-ceo", "Leadership", "https://x.test/about-us/leadership", "page", [
        "Jane Rivera is the chief executive officer and founder of the company.",
    ]),
    ("d-privacy", "Privacy policy", "https://x.test/privacy", "policy", [
        "We process personal data in line with the GDPR and keep it for two years.",
    ]),
    ("d-nav", "Main menu", None, "navigation", [
        "Services: cloud migration, FinOps, hosting, testing, data and analytics.",
    ]),
]  # fmt: skip


def settings_for(**update):
    base = {
        "min_score": 0.0,
        "candidates_per_query": 6,
        "rerank_candidates": 5,
        "min_rerank_score": 3.0,
        "top_k": 3,
        "max_per_source": 1,
        "recency": False,
        "context_compression": False,
    }
    base.update(update)
    return PROFILE.retrieval.model_copy(update=base)


@pytest.fixture
async def store(settings, fake_models):
    store = KnowledgeStore(settings)
    await store.ensure_collection()
    embedder = llm_module.embeddings()  # the fake bag-of-words embeddings (no network)
    sparse = Bm25Encoder()
    points = []
    for document_id, title, url, content_type, chunks in DOCS:
        vectors = embedder.embed_documents(chunks)
        for index, (text, dense) in enumerate(zip(chunks, vectors, strict=True)):
            points.append(
                models.PointStruct(
                    id=point_id(document_id, index),
                    vector={"dense": dense, "sparse": sparse.encode_document(text)},
                    payload={
                        "site_id": SITE,
                        "source_id": "web",
                        "document_id": document_id,
                        "chunk_index": index,
                        "content_type": content_type,
                        "title": title,
                        "url": url,
                        "heading_path": "",
                        "headline": "",
                        "summary": "",
                        "text": text,
                    },
                )
            )
    await store.upsert(points)
    yield store
    await store.close()


@pytest.fixture
def counters(monkeypatch, fake_models):
    """Count embedding calls on the fake embedder (model calls are in fake_models.calls)."""
    embedder = llm_module.embeddings()
    counts = {"embed": 0}
    original_documents, original_query = embedder.aembed_documents, embedder.aembed_query

    async def documents(texts):
        counts["embed"] += 1
        return await original_documents(texts)

    async def query(text):
        counts["embed"] += 1
        return await original_query(text)

    monkeypatch.setattr(embedder, "aembed_documents", documents)
    monkeypatch.setattr(embedder, "aembed_query", query)
    return counts


def forbid_writes(monkeypatch, store: KnowledgeStore) -> None:
    """Make every Qdrant write method fail loudly."""
    names = (
        "upsert", "set_payload", "overwrite_payload", "delete", "delete_payload", "clear_payload",
        "update_vectors", "delete_vectors", "create_collection", "delete_collection",
        "recreate_collection", "create_payload_index", "batch_update_points", "upload_points",
    )  # fmt: skip

    def refuse(*args, **kwargs):
        raise AssertionError("a Qdrant write was attempted")

    for name in names:
        if hasattr(store.client, name):
            monkeypatch.setattr(store.client, name, refuse)


def snapshot(result) -> list:
    return [(c.id, c.retrieval_score, c.rerank_score, c.text) for c in result.chunks]


async def traced_run(store, settings=None, question=QUESTION):
    retriever = AdvancedRetriever(store, PROFILE)
    trace = RetrievalTrace(question, source="test")
    result = await retriever.retrieve(question, settings=settings or settings_for(), trace=trace)
    await trace.record_channels(store, SITE)
    trace.finish()
    return retriever, result, trace


# --- 1, 9, 10: tracing changes nothing and costs no extra model/embedding calls -----------


async def test_tracing_does_not_change_results_or_model_calls(store, fake_models, counters):
    retriever = AdvancedRetriever(store, PROFILE)
    settings = settings_for()

    calls_before = len(fake_models.calls)
    plain = await retriever.retrieve(QUESTION, settings=settings)
    plain_calls, plain_embeds = len(fake_models.calls) - calls_before, counters["embed"]

    calls_before, embeds_before = len(fake_models.calls), counters["embed"]
    trace = RetrievalTrace(QUESTION, source="test")
    traced = await retriever.retrieve(QUESTION, settings=settings, trace=trace)
    assert len(fake_models.calls) - calls_before == plain_calls
    assert counters["embed"] - embeds_before == plain_embeds

    assert snapshot(traced) == snapshot(plain)
    assert [c.id for c in traced.candidates] == [c.id for c in plain.candidates]
    assert traced.plan == plain.plan

    # The channel re-run is read-only Qdrant work: no model or embedding call at all.
    calls_before, embeds_before = len(fake_models.calls), counters["embed"]
    await trace.record_channels(store, SITE)
    assert len(fake_models.calls) == calls_before and counters["embed"] == embeds_before


# --- 2, 3: dense and sparse candidates ------------------------------------------------------


async def test_dense_and_sparse_candidates_match_direct_queries(store):
    _, result, trace = await traced_run(store)
    data = trace.to_dict()
    search = data["searches"][0]
    assert search["hybrid"] and search["channels"].startswith("recorded")
    record = trace.searches[0]
    query_vector = llm_module.embeddings().embed_query(record.query)
    query_filter = store.site_filter(SITE)

    dense = await store.client.query_points(
        store.collection, query=query_vector, using=DENSE, query_filter=query_filter,
        limit=record.limit, score_threshold=record.min_score,
    )  # fmt: skip
    assert [h[0] for h in search["dense"]] == [str(p.id) for p in dense.points]
    assert [h[1] for h in search["dense"]] == list(range(1, len(dense.points) + 1))
    assert search["dense"][0][2] == pytest.approx(dense.points[0].score, abs=1e-6)

    sparse_vector = Bm25Encoder().encode_query(record.query)
    sparse = await store.client.query_points(
        store.collection, query=sparse_vector, using=SPARSE, query_filter=query_filter,
        limit=record.limit,
    )  # fmt: skip
    assert [h[0] for h in search["sparse"]] == [str(p.id) for p in sparse.points]

    # The fused list is exactly what the pipeline's own search returned.
    fused = await store.search(
        site_id=SITE, dense_vector=query_vector, sparse_vector=sparse_vector,
        limit=record.limit, min_score=record.min_score,
    )  # fmt: skip
    assert [h[0] for h in search["fused"]] == [hit.id for hit in fused]
    # Every listed point has source metadata, and no vector is serialised.
    assert all(h[0] in data["candidates"] for h in search["dense"] + search["sparse"])
    assert "dense_vector" not in json.dumps(data)


async def test_dense_only_search_is_labelled(store):
    _, _, trace = await traced_run(store, settings_for(hybrid_search=False))
    search = trace.to_dict()["searches"][0]
    assert search["hybrid"] is False and search["sparse"] is None
    assert search["channels"].startswith("dense only")


# --- 4: fusion ------------------------------------------------------------------------------


async def test_fusion_ranks_and_scores(store):
    _, result, trace = await traced_run(store)
    data = trace.to_dict()
    assert [f["point_id"] for f in data["fusion"]] == [c.id for c in result.candidates]
    assert [f["rrf_rank"] for f in data["fusion"]] == list(range(1, len(result.candidates) + 1))
    assert [f["rrf_score"] for f in data["fusion"]] == [
        c.retrieval_score for c in result.candidates
    ]
    for item in data["fusion"]:
        dense, sparse = best_ranks(data, item["point_id"])
        channel = channel_of(data, item["point_id"])
        assert (
            channel
            == {
                (True, True): "dense + sparse",
                (True, False): "dense",
                (False, True): "sparse",
                (False, False): "neither channel's top list",
            }[(dense is not None, sparse is not None)]
        )


# --- 5, 6: reranking and final selection ------------------------------------------------------


async def test_rerank_and_exclusions_recorded_without_changing_order(store):
    _, result, trace = await traced_run(store)
    data = trace.to_dict()
    rerank = data["rerank"]
    assert rerank["status"] == "scored" and rerank["limit"] == 5
    assert [s["point_id"] for s in rerank["sent"]] == [c.id for c in result.candidates[:5]]
    # Candidates beyond the rerank limit are excluded with the exact rule.
    beyond = {c.id for c in result.candidates[5:]}
    limit_exclusions = {e["point_id"] for e in data["exclusions"] if e["stage"] == "rerank limit"}
    assert limit_exclusions == beyond
    # Below-floor chunks carry their score and the floor.
    for exclusion in (e for e in data["exclusions"] if e["stage"] == "rerank"):
        assert "below minRerankScore 3" in exclusion["reason"]
        assert exclusion["rerank_score"] < 3
    # Final selection = the pipeline's own output, in order, with its scores.
    assert [f["point_id"] for f in data["final"]] == [c.id for c in result.chunks]
    assert [f["rerank_score"] for f in data["final"]] == [c.rerank_score for c in result.chunks]
    # The cloud page has 3 matching chunks and maxPerSource=1: the cap is recorded.
    capped = [e for e in data["exclusions"] if e["stage"] == "diversify"]
    assert capped and all(
        "maxPerSource=1" in e["reason"] or "same text" in e["reason"] for e in capped
    )
    for chunk in result.chunks:
        assert status_of(data, chunk.id) == "selected"


async def test_reranking_disabled_is_recorded(store):
    _, result, trace = await traced_run(store, settings_for(reranking=False))
    assert trace.rerank["status"].startswith("disabled")
    assert [f["point_id"] for f in trace.final] == [c.id for c in result.chunks]


def test_diversify_and_to_sources_report_without_changing_output():
    def chunk(cid, url, text, content_type="page"):
        return RetrievedChunk(id=cid, text=text, url=url, title=cid, content_type=content_type)

    chunks = [
        chunk("a", "u1", "one"), chunk("b", "u1", "two"), chunk("c", "u2", "one"),
        chunk("n", None, "menu", "navigation"), chunk("d", "u3", "three"), chunk("e", "u4", "four"),
    ]  # fmt: skip
    dropped = []
    assert diversify(chunks, 1, dropped=dropped) == diversify(chunks, 1)
    assert {(c.id, reason.split(" ")[0]) for c, reason in dropped} == {("b", "page"), ("c", "same")}
    notes = []
    assert to_sources(chunks, 2, notes=notes) == to_sources(chunks, 2)
    reasons = dict(notes)
    assert reasons["n"].startswith("navigation") and reasons["b"].startswith("same page")
    assert reasons["d"] == "beyond maxCitations=2" and reasons["e"] == "beyond maxCitations=2"


async def test_assistant_trace_records_context_and_citations_not_the_answer(store):
    retriever = AdvancedRetriever(store, PROFILE)
    assistant = Assistant(PROFILE, retriever, MemoryConversationStore(3600, 20))
    settings = settings_for(top_k=4, max_per_source=2)
    history = [
        {"role": "user", "content": "my email is jane@example.com"},
        {"role": "assistant", "content": "ok"},
    ]

    plain = TurnResult()
    async for _ in assistant.stream_turn(QUESTION, history, settings, plain):
        pass
    trace = RetrievalTrace(QUESTION, source="test", history_turns=len(history))
    traced = TurnResult()
    async for _ in assistant.stream_turn(QUESTION, history, settings, traced, trace=trace):
        pass

    assert traced.answer == plain.answer and traced.sources == plain.sources
    assert [c.id for c in traced.used_chunks] == [c.id for c in plain.used_chunks]
    data = trace.to_dict()
    assert data["outcome"] == "grounded"
    assert data["context"]["used"] == [c.id for c in traced.used_chunks]
    assert data["context"]["sources"] == [{"title": s.title, "url": s.url} for s in traced.sources]
    text = json.dumps(data)
    assert traced.answer not in text  # the answer is never stored
    assert "jane@example.com" not in text and data["history_turns"] == 2  # history: count only


# --- 7, 8: missing fields, failures ------------------------------------------------------------


def test_minimal_and_unreadable_traces_render():
    assert "unreadable" in trace_tab.trace_html({"no": "question"})
    html = trace_tab.trace_html({"question": "What is FinOps?"})
    for section in (
        "Query and rewriting",
        "Dense candidates",
        "Fusion",
        "Reranking",
        "Final selected",
    ):
        assert section in html
    assert "No search was run" in html and "<script>" not in trace_tab.trace_html(
        {"question": "<script>x</script>"}
    )


async def test_channels_not_recorded_is_explicit(store):
    retriever = AdvancedRetriever(store, PROFILE)
    trace = RetrievalTrace(QUESTION, source="test")
    await retriever.retrieve(QUESTION, settings=settings_for(), trace=trace)
    trace.finish()  # no record_channels()
    data = trace.to_dict()
    assert all(s["dense"] is None and s["channels"] == "not recorded" for s in data["searches"])
    assert channel_of(data, data["fusion"][0]["point_id"]) == "channels not recorded"
    assert "not recorded" in trace_tab.trace_html(data)


async def test_planner_failure_is_recorded_and_retrieval_still_works(store, fake_models):
    def failing(schema, prompt):
        if schema is QueryPlan:
            raise RuntimeError("Budget has been exceeded")
        from tests.conftest import default_structured

        return default_structured(schema, prompt)

    fake_models.structured_reply = failing
    _, result, trace = await traced_run(store)
    assert trace.planning["status"].startswith("failed (RuntimeError)")
    assert trace.planning["rewritten"] is False and result.chunks


async def test_failed_retrieval_keeps_a_partial_trace(store, monkeypatch):
    embedder = llm_module.embeddings()

    async def broken(texts):
        raise ConnectionError("gateway unreachable")

    monkeypatch.setattr(embedder, "aembed_documents", broken)
    retriever = AdvancedRetriever(store, PROFILE)
    trace = RetrievalTrace(QUESTION, source="test")
    with pytest.raises(ConnectionError):
        await retriever.retrieve(QUESTION, settings=settings_for(), trace=trace)
    trace.fail(ConnectionError("gateway unreachable"))
    data = json.loads(json.dumps(trace.to_dict()))  # serialisable
    assert data["status"] == "failed" and "ConnectionError" in data["error"]
    assert data["planning"]["status"] == "planned" and data["searches"] == []
    assert "Failed: ConnectionError" in trace_tab.trace_html(data)


# --- 9: evaluation with and without traces; persistence ------------------------------------


async def test_evaluation_results_identical_with_and_without_traces(store, tmp_path):
    retriever = AdvancedRetriever(store, PROFILE)
    test = TestQuestion(
        question=QUESTION, keywords=["hosting costs"], expected_urls=["/services/cloud"]
    )
    plain = await evaluate_retrieval(retriever, test, settings_for())
    sink: list = []
    traced = await evaluate_retrieval(retriever, test, settings_for(), trace_sink=sink)
    assert plain.model_dump(exclude={"latency_ms"}) == traced.model_dump(exclude={"latency_ms"})
    assert len(sink) == 1 and sink[0].status == "complete"
    assert sink[0].outcome == "retrieval only (no answer generated)"

    run = tmp_path / "20261201-120000-retrieval.json"
    path = trace_store.save_traces(run, sink, tmp_path / "traces")
    assert path.name == "20261201-120000-retrieval.traces.jsonl"
    loaded, skipped = trace_store.load_traces(path)
    assert skipped == 0 and loaded[0]["question"] == QUESTION
    assert trace_store.save_traces(run, [], tmp_path / "traces") is None  # nothing to save
    with pytest.raises(FileExistsError):  # a trace file is never overwritten
        trace_store.save_traces(run, sink, tmp_path / "traces")


def test_trace_file_with_bad_lines_is_read_safely(tmp_path):
    path = tmp_path / "x.traces.jsonl"
    path.write_text('{"question": "ok"}\nnot json\n[1, 2]\n\n', encoding="utf-8")
    traces, skipped = trace_store.load_traces(path)
    assert [t["question"] for t in traces] == ["ok"] and skipped == 2


# --- 11: no Qdrant writes ------------------------------------------------------------------------


async def test_tracing_never_writes_to_qdrant(store, monkeypatch):
    forbid_writes(monkeypatch, store)
    _, result, trace = await traced_run(store)
    assert trace.status == "complete" and result.chunks


# --- 7: historical evaluation runs still load, and say "not recorded" ----------------------------


def test_historical_runs_load_and_report_no_trace(tmp_path, monkeypatch):
    if not RESULTS_DIR.exists():
        pytest.skip("no saved runs in this checkout")
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in RESULTS_DIR.rglob("*.json")}
    monkeypatch.setattr(trace_store, "trace_dir", lambda: tmp_path / "no-traces")
    records = run_catalog.scan_runs(RESULTS_DIR)
    assert records and all(r.status != "unreadable" for r in records)
    options = trace_tab.run_options()
    assert options and all("no trace" in label for label, _ in options)
    traces, message = trace_tab.traces_for(options[0][1])
    assert traces == [] and message == trace_tab.NOT_RECORDED
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in RESULTS_DIR.rglob("*.json")}
    assert after == before
    assert not (tmp_path / "no-traces").exists()  # looking never creates a folder or file
