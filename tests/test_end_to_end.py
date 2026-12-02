"""
End to end, offline: a fake website is crawled, chunked, enriched, embedded and
stored in a temporary embedded Qdrant; then questions go through retrieval, the
assistant, the HTTP API (JSON and streaming) and the evaluation harness.

Models are the fakes from conftest.py, so this tests the *plumbing* - every
component wired together exactly as in production - not answer quality.
"""

from __future__ import annotations

import json
import re

import httpx
import pytest
from fastapi.testclient import TestClient

import shopsage.ingestion.pipeline as pipeline_module
from shopsage.conversation.store import MemoryConversationStore
from shopsage.evaluation.evaluator import evaluate_answer, evaluate_retrieval, summarize_retrieval
from shopsage.evaluation.test_data import TestQuestion
from shopsage.export import export_chunks
from shopsage.ingestion.pipeline import IngestionPipeline
from shopsage.ingestion.snapshots import SnapshotWriter, load_snapshot
from shopsage.rag.assistant import Assistant
from shopsage.rag.retriever import AdvancedRetriever, KnowledgeBaseRetriever
from shopsage.scraper import WebsiteCrawler
from shopsage.services import Services
from shopsage.settings import PROJECT_ROOT
from shopsage.site_profile import ClassifyRule, load_site_profile
from shopsage.vector_store import KnowledgeStore

ORIGIN = "https://example.test"


def page(title: str, body: str) -> str:
    return (
        f"<!doctype html><html lang='en'><head><title>{title}</title></head>"
        f"<body><nav><ul><li><a href='/'>Home</a></li></ul></nav><main>{body}</main></body></html>"
    )


PAGES = {
    "/": page(
        "Home",
        "<h1>Acme Consulting</h1><p>Acme Consulting helps companies modernise their software. "
        "See <a href='/about/'>about us</a>, <a href='/services/cloud/'>cloud services</a> and "
        "<a href='/privacy/'>privacy</a>.</p>",
    ),
    "/about/": page(
        "About us",
        "<h1>About us</h1><h2>History</h2><p>Acme Consulting was founded in 2009 by "
        "Jane Rivera in Lisbon. The company now employs four hundred engineers across "
        "three continents and serves clients in publishing and healthcare.</p>",
    ),
    "/services/cloud/": page(
        "Cloud services",
        "<h1>Cloud migration</h1><p>We move workloads to the cloud with a "
        "four step migration plan: assess, plan, migrate and operate. Cloud "
        "operations teams keep migrated systems healthy around the clock.</p>",
    ),
    "/privacy/": page(
        "Privacy policy",
        "<h1>Privacy</h1><p>We process personal data only to answer enquiries, "
        "and we never sell personal data to third parties under any circumstance.</p>",
    ),
}


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    key = path if path.endswith("/") else path + "/"
    if path == "/robots.txt":
        return httpx.Response(404)
    for candidate in (path, key):
        if candidate in PAGES:
            return httpx.Response(200, text=PAGES[candidate], headers={"content-type": "text/html"})
    return httpx.Response(404)


async def instant(_seconds: float) -> None:
    return None


@pytest.fixture
def profile():
    base = load_site_profile(PROJECT_ROOT / "config" / "site-profile.json")
    source = base.content.sources[0].model_copy(
        update={
            "id": "test-site",
            "start_urls": [f"{ORIGIN}/"],
            "sitemaps": [],
            "allowed_hosts": ["example.test"],
            "include": [],
            "exclude": [],
            "classify": [ClassifyRule(pattern="/privacy", content_type="policy")],
            "max_pages": 20,
            "respect_robots_txt": True,
        }
    )
    return base.model_copy(
        update={
            "identity": base.identity.model_copy(
                update={"site_id": "test", "company_name": "Acme Consulting"}
            ),
            "content": base.content.model_copy(update={"sources": [source]}),
        }
    )


@pytest.fixture
async def services(settings, fake_models, profile, monkeypatch):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        pipeline_module,
        "build_crawlers",
        lambda prof, source_id=None: [
            WebsiteCrawler(s, prof.identity.site_id, client=client, sleep=instant)
            for s in prof.content.sources
        ],
    )
    store = KnowledgeStore(settings)
    retriever = AdvancedRetriever(store, profile)
    conversations = MemoryConversationStore(3600, 20)
    built = Services(
        settings,
        profile,
        store,
        retriever,
        conversations,
        Assistant(profile, retriever, conversations),
    )
    yield built
    await client.aclose()
    await store.close()


async def test_ingest_is_idempotent_and_enriched(services, fake_models):
    pipeline = IngestionPipeline(services.profile, services.settings, services.store)
    first = (await pipeline.run()).sources[0]
    assert first.failures == 0 and first.documents_processed >= 4 and first.chunks_written >= 4

    # The contextual strategy asked the LLM for headlines, and they were stored.
    stored = [
        p.payload
        async for p in services.store.scroll_points(
            services.store.site_filter("test"), payload=True
        )
    ]
    page_chunks = [p for p in stored if p["content_type"] != "navigation"]
    assert page_chunks and all(p["headline"].startswith("Headline") for p in page_chunks)
    assert any(p["content_type"] == "policy" for p in stored)

    # Second run: nothing changed, so nothing is re-processed (no LLM, no embedding).
    calls_before = len(fake_models.calls)
    second = (await pipeline.run()).sources[0]
    assert second.documents_processed == 0 and second.documents_unchanged == second.documents_seen
    assert len(fake_models.calls) == calls_before


async def _stored_chunks(store) -> list[dict]:
    return [p.payload async for p in store.scroll_points(store.site_filter("test"), payload=True)]


async def test_ingest_saves_a_snapshot_that_rebuilds_the_index(services, monkeypatch):
    settings = services.settings
    pipeline = IngestionPipeline(services.profile, settings, services.store)
    report = await pipeline.run(snapshot=SnapshotWriter.start(settings.snapshot_path, "test"))
    crawled = report.sources[0]
    before = sorted(
        (c["document_id"], c["chunk_index"], c["text"])
        for c in await _stored_chunks(services.store)
    )

    # The snapshot is readable markdown, laid out like week-5's knowledge-base folder.
    snapshot = load_snapshot(settings.snapshot_path, "test")
    assert report.snapshot == snapshot.id and snapshot.document_count == crawled.documents_seen
    about = (snapshot.folder / "test-site" / "page" / "about.md").read_text(encoding="utf-8")
    assert "founded in 2009" in about and 'title: "About us"' in about
    assert (snapshot.folder / "test-site" / "policy" / "privacy.md").is_file()

    # Rebuild from scratch WITHOUT crawling: any attempt to crawl fails the test.
    def no_crawling(*args, **kwargs):
        raise AssertionError("index must not crawl")

    monkeypatch.setattr(pipeline_module, "build_crawlers", no_crawling)
    rebuilt = await pipeline.run(recreate=True, sources=snapshot.sources())
    assert rebuilt.sources[0].documents_processed == crawled.documents_seen
    after = sorted(
        (c["document_id"], c["chunk_index"], c["text"])
        for c in await _stored_chunks(services.store)
    )
    assert after == before
    assert "2009" in (await services.retriever.retrieve("When was Acme founded?")).chunks[0].text

    # Same ids and hashes as the crawl: indexing it again changes nothing.
    again = (await pipeline.run(sources=snapshot.sources())).sources[0]
    assert again.documents_processed == 0 and again.documents_unchanged == crawled.documents_seen


async def test_edited_snapshot_file_is_skipped_and_blocks_pruning(services):
    settings = services.settings
    pipeline = IngestionPipeline(services.profile, settings, services.store)
    await pipeline.run(snapshot=SnapshotWriter.start(settings.snapshot_path, "test"))
    snapshot = load_snapshot(settings.snapshot_path, "test")
    stored_before = len(await _stored_chunks(services.store))

    about = snapshot.folder / "test-site" / "page" / "about.md"
    about.write_text(about.read_text(encoding="utf-8").replace("2009", "1999"), encoding="utf-8")

    report = (await pipeline.run(sources=snapshot.sources())).sources[0]
    assert report.failures == 1 and report.prune_skipped_reason  # unreadable != removed
    assert len(await _stored_chunks(services.store)) == stored_before
    assert "2009" in (await services.retriever.retrieve("When was Acme founded?")).chunks[0].text


async def test_export_writes_every_stored_chunk(services, tmp_path):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    stored = await _stored_chunks(services.store)

    output = tmp_path / "export"
    summary = await export_chunks(services.store, "test", output)
    assert summary["chunks"] == len(stored)
    assert len((output / "chunks.jsonl").read_text(encoding="utf-8").splitlines()) == len(stored)
    about = (output / "page" / "about.md").read_text(encoding="utf-8")
    assert about.startswith("# About us") and "## Chunk 0" in about and "2009" in about
    assert (output / "policy" / "privacy.md").is_file()

    # Re-exporting replaces the folder; a folder the export did not create is refused.
    assert (await export_chunks(services.store, "test", output))["chunks"] == len(stored)
    foreign = tmp_path / "my-notes"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError):
        await export_chunks(services.store, "test", foreign)
    assert (foreign / "keep.txt").read_text(encoding="utf-8") == "mine"


async def test_retrieval_answers_and_refuses(services):
    await IngestionPipeline(services.profile, services.settings, services.store).run()

    result = await services.retriever.retrieve("When was Acme Consulting founded?")
    assert result.chunks and "2009" in result.chunks[0].text
    assert result.chunks[0].rerank_score is not None

    # The LangChain retriever interface returns the same chunks as LangChain Documents.
    documents = await KnowledgeBaseRetriever(pipeline=services.retriever).ainvoke(
        "cloud migration plan"
    )
    assert any("migration" in doc.page_content for doc in documents)

    # Nothing about this on the site: the reranker floor leaves no chunks -> no answer.
    turn = await services.assistant.answer_question("zebra quantum bitcoin price")
    assert turn.outcome == "no_answer" and turn.answer == services.profile.prompts.no_answer_message
    assert turn.sources == []


# Words about the pipeline rather than the company: a customer should never read them.
INTERNAL_TERMS = re.compile(r"retriev|context|excerpt|knowledge base|chunk|search result", re.I)


async def streamed_and_plain(assistant: Assistant, message: str):
    """The same message through the SSE path and the JSON path."""
    events = [event async for event in assistant.chat_stream(message)]
    streamed = "".join(event["text"] for event in events if event["type"] == "delta")
    reply = events[-1]["reply"]
    assert streamed == reply.answer
    return reply, await assistant.chat(message)


async def test_no_answer_reply_is_customer_facing(services, fake_models):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    calls = len(fake_models.calls)

    streamed, plain = await streamed_and_plain(services.assistant, "zebra quantum bitcoin price")

    assert streamed.answer == plain.answer
    assert not INTERNAL_TERMS.search(plain.answer)
    # Not verified, so not claimed: "couldn't find", never "not on the website".
    assert "couldn't find" in plain.answer and "website" not in plain.answer.lower()
    assert f"]({services.profile.identity.support_url})" in plain.answer  # a link, not a question
    assert plain.sources == []
    # Still decided by the application: the answering model is never asked to improvise.
    assert not [kind for kind, _ in fake_models.calls[calls:] if kind == "chat"]


async def test_answer_instructions_keep_pipeline_terms_out_of_replies(services, fake_models):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    fake_models.reply = lambda prompt: "Acme Consulting was founded in 2009."

    streamed, plain = await streamed_and_plain(
        services.assistant, "When was Acme Consulting founded?"
    )

    # A normal answer is the model's own text, with its sources, on both paths.
    assert streamed.answer == plain.answer == "Acme Consulting was founded in 2009."
    assert plain.sources and plain.grounded
    prompt = [text for kind, text in fake_models.calls if kind == "chat"][-1]
    assert "2009" in prompt  # the excerpts still reach the model, and only they ground it
    assert "Answer using only these excerpts" in prompt
    assert "## Retrieved context" not in prompt
    assert "never refer to them" in prompt
    assert "I couldn't find that in the information available to me" in prompt
    assert f"The contact page is {services.profile.identity.support_url}" in prompt


async def test_answer_instructions_without_a_support_url(services, fake_models):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    identity = services.profile.identity.model_copy(update={"support_url": None})
    profile = services.profile.model_copy(update={"identity": identity})
    assistant = Assistant(profile, services.retriever, services.conversations)

    await assistant.answer_question("When was Acme Consulting founded?")

    prompt = [text for kind, text in fake_models.calls if kind == "chat"][-1]
    assert "The contact page is" not in prompt and "{contact}" not in prompt


async def test_conversation_history_is_stored_redacted(services):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    reply = await services.assistant.chat("Who founded Acme? my email is jo@example.com")
    assert reply.grounded and reply.sources
    history = await services.conversations.history("test", reply.conversation_id, 10)
    assert "jo@example.com" not in history[0]["content"]
    assert history[1]["content"] == reply.answer


async def test_evaluation_harness(services):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    tests = [
        TestQuestion(
            question="When was Acme founded?",
            keywords=["2009", "Jane Rivera"],
            category="direct_fact",
            expected_urls=["/about"],
            reference_answer="2009, by Jane Rivera.",
        ),
        TestQuestion(question="zebra quantum bitcoin", unanswerable=True, category="unanswerable"),
    ]
    rows = [(t, await evaluate_retrieval(services.retriever, t)) for t in tests]
    assert rows[0][1].mrr == 1.0 and rows[0][1].url_hit and rows[0][1].passed
    assert rows[1][1].refused and rows[1][1].passed
    summary = summarize_retrieval(rows)
    assert summary["pass_rate"] == 100.0 and summary["refusal_accuracy"] == 100.0

    answer = await evaluate_answer(services.assistant, tests[0])
    assert answer.evaluation is not None and answer.evaluation.groundedness == 5


async def test_http_api(services):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    from shopsage.api.app import create_app

    with TestClient(create_app(services)) as http:
        assert http.get("/health").json()["status"] == "ok"
        ready = http.get("/health/ready")
        assert ready.status_code == 200, ready.json()
        assert http.get("/v1/config").json()["companyName"] == "Acme Consulting"

        reply = http.post("/v1/chat", json={"message": "When was Acme founded?"})
        body = reply.json()
        assert reply.status_code == 200 and body["conversationId"].startswith("c_")
        assert set(body) == {"conversationId", "messageId", "answer", "sources", "finishReason"}
        assert reply.headers["RateLimit-Limit"] and reply.headers["X-Request-Id"]

        bad = http.post("/v1/chat", json={"message": "hi", "temperature": 2})
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "VALIDATION_FAILED"

        with http.stream(
            "POST",
            "/v1/chat/stream",
            json={
                "message": "Tell me about cloud migration",
                "conversationId": body["conversationId"],
            },
        ) as stream:
            raw = "".join(stream.iter_text())
        events = [
            (block.split("\n")[0][7:], json.loads(block.split("\n")[1][6:]))
            for block in raw.strip().split("\n\n")
            if block.startswith("event:")
        ]
        names = [name for name, _ in events]
        assert names[0] == "start" and names[-1] == "done" and "delta" in names and "tool" in names
        assert events[-1][1]["conversationId"] == body["conversationId"]


async def test_admin_dashboard_and_vector_plot(services, monkeypatch):
    await IngestionPipeline(services.profile, services.settings, services.store).run()
    from shopsage.visualize import vector_figure

    figure = await vector_figure(
        services.store, "test", question="When was Acme founded?", retriever=services.retriever
    )
    names = [trace.name for trace in figure.data]
    assert "question" in names and "retrieved for question" in names

    # Mount the Gradio admin UI (password protected) and check it is served.
    monkeypatch.setattr(services.settings, "admin_enabled", True)
    monkeypatch.setattr(services.settings, "admin_password", __import__("pydantic").SecretStr("pw"))
    import shopsage.api.app as app_module

    monkeypatch.setattr(app_module, "get_settings", lambda: services.settings)
    with TestClient(app_module.create_app(services)) as http:
        assert http.get("/admin/", follow_redirects=True).status_code == 200
        assert http.get("/widget/shopsage.min.js").status_code == 200
