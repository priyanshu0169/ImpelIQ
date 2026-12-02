"""
Offline tests for the Knowledge explorer: corpus statistics, date coverage, the
document browser, the exact data-quality checks, reading a real (temporary) embedded
Qdrant without changing it, and the cached vector projection.
"""

from __future__ import annotations

import pytest
from qdrant_client import models

import shopsage.visualize as visualize
from shopsage.ingestion.sparse import Bm25Encoder
from shopsage.ui import knowledge
from shopsage.vector_store import KnowledgeStore, point_id

SITE = "test"


def payload(doc, index, title, url, content_type="blog", section="news", date=None, **extra):
    data = {
        "site_id": SITE,
        "source_id": "web",
        "document_id": doc,
        "chunk_index": index,
        "content_type": content_type,
        "title": title,
        "url": url,
        "heading_path": f"Part {index}",
        "headline": f"Headline {index}",
        "summary": f"Summary {index}",
        "text": f"Body text of {title} chunk {index}. " * 5,
        "section": section,
        "published_date": date,
        "published_date_status": "ok" if date else "not_extracted",
    }
    data.update(extra)
    return data


EXAMPLE_CO = "Acme Learning Partners with Example Co to Strengthen AI Content Licensing"
BANNER = "Redefining Publishing with AI. Digital-First. Inclusive."
PAYLOADS = [
    # A news page and a second page wrongly carrying the first page's title.
    payload(
        "d1",
        0,
        EXAMPLE_CO,
        "https://x.test/news/acme-learning-partners-with-example-co-to-strengthen-ai",
        date="2026-10-07",
    ),
    payload(
        "d1",
        1,
        EXAMPLE_CO,
        "https://x.test/news/acme-learning-partners-with-example-co-to-strengthen-ai",
        date="2026-10-07",
    ),
    payload(
        "d2",
        0,
        EXAMPLE_CO,
        "https://x.test/news/acme-learning-partners-with-sample-ai-to-make-governed-ai",
        date="2026-10-08",
    ),
    # Two events titled with the site's banner.
    payload(
        "d3",
        0,
        BANNER,
        "https://x.test/event/asae-2026",
        "guide",
        "event",
        "2026-08-15",
        event_start_date="2026-08-15",
    ),
    payload(
        "d4",
        0,
        BANNER,
        "https://x.test/event/london-tech-week-2026",
        "guide",
        "event",
        "2026-06-08",
    ),
    # A page whose title shares nothing with its URL, an undated page, a navigation doc.
    payload(
        "d5",
        0,
        "QA Reimagined Rewriting the Script",
        "https://x.test/services/software-testing-services",
        "page",
        None,
    ),
    payload("d6", 2, "About Acme Learning", "https://x.test/about-us", "page", None),
    payload("d6", 0, "About Acme Learning", "https://x.test/about-us", "page", None),
    payload("d7", 0, "Main menu", None, "navigation", None),
]


@pytest.fixture
def corpus():
    return knowledge.build_corpus(PAYLOADS)


def test_corpus_totals_and_distributions(corpus):
    assert len(corpus.documents) == 7 and corpus.chunks == 9
    types = knowledge.content_type_table(corpus).set_index("content type")
    assert types.loc["blog", "documents"] == 2 and types.loc["blog", "chunks"] == 3
    assert types.loc["page", "documents"] == 2 and types.loc["navigation", "chunks"] == 1
    sections = knowledge.section_table(corpus).set_index("section")
    assert sections.loc["news", "documents"] == 2
    assert sections.loc["news", "with publication date"] == 2
    assert sections.loc["news", "earliest"] == "2026-10-07"
    assert sections.loc["(no section)", "date coverage %"] == 0.0
    coverage = knowledge.date_coverage(corpus)
    assert coverage["with_publication_date"] == 4
    assert coverage["earliest"] == "2026-06-08" and coverage["latest"] == "2026-10-08"
    assert coverage["events_with_start_date"] == 1
    assert coverage["status"] == {"ok": 4, "not_extracted": 3}


def test_documents_keep_chunk_order_and_tolerate_missing_fields():
    corpus = knowledge.build_corpus(
        [
            {"document_id": "a", "chunk_index": 1, "text": "second"},
            {"document_id": "a", "chunk_index": 0, "text": "first"},
            "not a payload",
        ]
    )
    doc = corpus.documents["a"]
    assert [c["text"] for c in doc.chunks] == ["first", "second"]
    assert doc.title == "" and doc.url is None and doc.content_type == "unknown"
    frame = knowledge.chunks_frame(doc)
    assert list(frame["#"]) == [0, 1]
    assert knowledge.build_corpus([]).chunks == 0


def test_repeated_titles_are_found_exactly(corpus):
    repeated = knowledge.repeated_titles(corpus).set_index("title")
    assert set(repeated.index) == {EXAMPLE_CO, BANNER}
    # The page whose address does not match the shared title is singled out.
    assert repeated.loc[EXAMPLE_CO, "URL that fits the title least"].endswith(
        "acme-learning-partners-with-sample-ai-to-make-governed-ai"
    )
    assert repeated.loc[BANNER, "URLs"] == 2
    # A title used by one URL (several chunks) is not "repeated".
    assert "About Acme Learning" not in repeated.index


def test_titles_unrelated_to_their_url(corpus):
    unrelated = knowledge.titles_unrelated_to_url(corpus)
    # "asae-2026" is too short to judge; "london-tech-week-2026" shares nothing with the
    # banner title; navigation documents are skipped.
    assert list(unrelated["URL"]) == [
        "https://x.test/event/london-tech-week-2026",
        "https://x.test/services/software-testing-services",
    ]
    assert knowledge.slug_overlap("Anything", None) is None
    assert knowledge.slug_overlap(
        "Partners with Example Co", "https://x.test/news/partner-example-co-deal"
    ) == pytest.approx(2 / 3)


def test_document_browser_filters_and_search(corpus):
    frame = knowledge.documents_frame(corpus)
    assert list(frame["published"][:2]) == ["2026-10-08", "2026-10-07"]  # newest first
    assert frame["published"].iloc[-1] == ""  # undated last
    assert len(knowledge.documents_frame(corpus, content_type="guide")) == 2
    assert len(knowledge.documents_frame(corpus, section="(no section)")) == 3
    found = knowledge.documents_frame(corpus, query="sample")
    assert list(found["document id"]) == ["d2"]
    choices = knowledge.document_choices(frame)
    assert choices[0][1] == "d2" and "sample" in choices[0][0]
    html = knowledge.document_html(corpus.documents["d3"])
    assert "2026-08-15" in html and "asae-2026" in html
    assert "<script>" not in knowledge.document_html(
        knowledge.build_corpus([payload("x", 0, "<script>alert(1)</script>", None)]).documents["x"]
    )


def test_documents_list_is_limited_and_escaped(corpus):
    frame = knowledge.documents_frame(corpus)
    html = knowledge.documents_html(frame, limit=3)
    assert "Showing the first 3 of 7" in html
    assert html.count("<tr>") == 1 + 3  # header + three documents
    unsafe = knowledge.build_corpus([payload("x", 0, "<b onclick=x>T</b>", "https://x.test/a")])
    assert "<b onclick" not in knowledge.documents_html(knowledge.documents_frame(unsafe))
    assert list(knowledge._empty_chunks().columns) == knowledge.CHUNK_COLUMNS


def test_summary_and_quality_html(corpus):
    identity = {"site_id": SITE, "collection": "kb", "mode": "embedded", "location": "/data/q"}
    html = knowledge.summary_html(corpus, identity)
    assert "7" in html and "9" in html and "Content types" in html
    quality = knowledge.quality_html(corpus)
    assert "Titles used by more than one URL" in quality and "2 titles" in quality


# --- Against a real embedded Qdrant (temporary folder) ------------------------------------------


async def _store_with_points(settings) -> KnowledgeStore:
    store = KnowledgeStore(settings)
    await store.ensure_collection()
    sparse = Bm25Encoder()
    points = []
    for item in PAYLOADS:
        number = int(item["document_id"][1:])
        dense = [0.0] * settings.embedding_dimensions
        dense[number % settings.embedding_dimensions] = 1.0
        dense[(number * 7 + item["chunk_index"]) % settings.embedding_dimensions] += 0.5
        points.append(
            models.PointStruct(
                id=point_id(item["document_id"], item["chunk_index"]),
                vector={"dense": dense, "sparse": sparse.encode_document(item["text"])},
                payload=item,
            )
        )
    await store.upsert(points)
    return store


async def _snapshot(store: KnowledgeStore) -> dict:
    return {
        str(point.id): (point.payload, point.vector)
        async for point in store.scroll_points(store.site_filter(SITE), payload=True, vectors=True)
    }


async def test_load_corpus_reads_the_store_without_changing_it(settings):
    store = await _store_with_points(settings)
    try:
        before = await _snapshot(store)
        cache = knowledge.CorpusCache()
        corpus = await cache.get(store, SITE)
        assert len(corpus.documents) == 7 and corpus.chunks == 9
        assert corpus.documents["d1"].chunks[1]["chunk_index"] == 1
        assert await cache.get(store, SITE) is corpus  # cached while the count is unchanged
        assert await cache.get(store, SITE, refresh=True) is not corpus
        assert await _snapshot(store) == before  # payloads and vectors untouched
    finally:
        await store.close()


async def test_vector_projection_is_computed_once(settings, monkeypatch, fake_models):
    store = await _store_with_points(settings)
    calls = []
    original = visualize._reduce

    def counting(vectors, dimensions, method):
        calls.append((len(vectors), dimensions, method))
        return original(vectors, dimensions, method)

    monkeypatch.setattr(visualize, "_reduce", counting)
    try:
        cache = visualize.ProjectionCache()
        first = await visualize.vector_figure(store, SITE, dimensions=2, method="pca", cache=cache)
        second = await visualize.vector_figure(store, SITE, dimensions=2, method="pca", cache=cache)
        assert len(calls) == 1 and cache.last_hit
        assert "computed in" in first.layout.title.text and "cached" in second.layout.title.text
        # Another projection is computed (once) separately.
        await visualize.vector_figure(store, SITE, dimensions=3, method="pca", cache=cache)
        assert len(calls) == 2
        # A question is placed near its neighbours without a new projection.
        figure = await visualize.vector_figure(
            store, SITE, dimensions=2, method="pca", question="Example Co partners", cache=cache
        )
        assert len(calls) == 2
        assert "question" in [trace.name for trace in figure.data]
        assert "approximate" in figure.layout.title.text
    finally:
        await store.close()
