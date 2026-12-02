"""
Offline tests for progressive disclosure in Observability and the Knowledge explorer:
a readable summary first, technical sections collapsed, no filesystem path in the UI,
metadata issues found and filterable. Pure functions only - no store, no gateway.
"""

from __future__ import annotations

from shopsage.ui import answer_tab, knowledge, trace_tab

CANDIDATES = {
    "p1": {"title": "Services", "url": "https://x.test/services", "document_id": "d1"},
    "p2": {"title": "Services", "url": "https://x.test/services", "document_id": "d1"},
    "p3": {"title": "About", "url": "https://x.test/about", "document_id": "d2"},
    "p4": {"title": "Old news", "url": "https://x.test/news/old", "document_id": "d3"},
}


def _trace(**extra) -> dict:
    trace = {
        "question": "What services do you offer?",
        "trace_version": 3,
        "status": "complete",
        "outcome": "grounded",
        "source": "playground",
        "created_at": "2026-11-23T10:00:00",
        "candidates": CANDIDATES,
        "fusion": [
            {"point_id": p, "rrf_rank": i + 1, "rrf_score": 1 / (61 + i)}
            for i, p in enumerate(CANDIDATES)
        ],
        "final": [
            {"order": 1, "point_id": "p1"},
            {"order": 2, "point_id": "p2"},
            {"order": 3, "point_id": "p3"},
        ],
        "context": {
            "used": ["p1", "p2", "p3"],
            "sources": [{"title": "Services", "url": "https://x.test/services"}],
        },
        "timings_ms": {"plan": 100, "search": 400, "rerank": 50},
    }
    trace.update(extra)
    return trace


def _generation(**extra) -> dict:
    gen = {
        "status": "completed",
        "model_called": True,
        "returned_to_caller": True,
        "timings_ms": {"first_answer_event_ms": 1200, "total_ms": 4000},
        "usage": {"measurement": "reported", "input_tokens": 10, "output_tokens": 5},
    }
    gen.update(extra)
    return gen


def _top_level_open(html: str, title: str) -> bool:
    """Whether the <details> whose summary starts with `title` is open."""
    at = html.index(f">{title}")
    tag = html[html.rindex("<details", 0, at) : at]
    return " open " in tag.split(">", 1)[0] + " "


# --- Retrieval trace -----------------------------------------------------------------------------


def test_trace_opens_with_a_readable_summary_and_hides_the_stages():
    html = trace_tab.trace_html(_trace())
    summary, technical = html.split("Technical details", 1)
    assert "Request summary" in summary and "Answered from the knowledge base" in summary
    assert "Candidates found" in summary and "Given to the model" in summary
    assert "550 ms" in summary  # plan + search + rerank
    assert "Sources shown to the visitor" in summary and "https://x.test/services" in summary
    for stage in (
        "1. Query and rewriting",
        "2. Dense candidates",
        "4. Fusion",
        "5. Reranking",
        "6. Final selected context",
    ):
        assert stage in technical
        assert not _top_level_open(html, stage)  # only the summary is visible by default


def test_trace_summary_outcomes_are_plain_and_never_guessed():
    assert "Not answered" in trace_tab.trace_html(_trace(outcome="no_answer"))
    assert "Small talk" in trace_tab.trace_html(_trace(outcome="conversational"))
    assert "Retrieval only" in trace_tab.trace_html(_trace(outcome=None, context=None))
    assert "Failed before it finished" in trace_tab.trace_html(_trace(status="failed", error="x"))


def test_trace_links_are_only_http_and_escaped():
    assert "<a " not in trace_tab.safe_link("t", "javascript:alert(1)")
    assert 'href="https://x.test/a?b=1&amp;c=2"' in trace_tab.safe_link(
        "t", "https://x.test/a?b=1&c=2"
    )
    assert "<script>" not in trace_tab.safe_link("<script>", "https://x.test")


def test_pages_selected_are_listed_once_each():
    pages = trace_tab.selected_pages(_trace())
    assert pages == [("Services", "https://x.test/services"), ("About", "https://x.test/about")]


# --- Answer observability -----------------------------------------------------------------------------


def test_answer_opens_with_summary_and_collapses_technical_sections():
    trace = _trace(
        generation=_generation(),
        citations={"status": "recorded", "summary": {"cited_sources": 1}, "citations": []},
    )
    html = answer_tab.answer_html(trace)
    summary, technical = html.split("Technical details", 1)
    assert "Answered" in summary and "1,200 ms" in summary and "4,000 ms" in summary
    for label in (
        "Pages retrieved",
        "Given to the model",
        "Shown to the visitor",
        "Linked in the answer",
    ):
        assert label in summary
    assert "not a check that the answer, or any claim in it, is correct" in summary
    for section in (
        "A. Answer summary",
        "B. Timing breakdown",
        "C. Token usage",
        "D. Citation",
        "E. Failure",
    ):
        assert section in technical
        assert not _top_level_open(html, section)  # nested lists inside D open with D


def test_source_ladder_keeps_retrieved_given_shown_and_linked_apart():
    trace = _trace(citations={"status": "recorded", "summary": {"cited_sources": 1}})
    ladder = {label: value for label, value, _ in answer_tab.source_ladder(trace)}
    assert ladder == {
        "Pages retrieved": "3",  # services, about, old news
        "Given to the model": "3 excerpts",
        "Shown to the visitor": "1",
        "Linked in the answer": "1",
    }
    unrecorded = {label: value for label, value, _ in answer_tab.source_ladder(_trace())}
    assert unrecorded["Linked in the answer"] == "not recorded"  # never 0 when unknown


def test_failed_answer_summary_names_the_stage_without_raw_error_text():
    gen = _generation(
        status="failed",
        failure_stage="retrieval",
        error_category="other",
        error="RuntimeError: secret detail",
        model_called=False,
        returned_to_caller=False,
    )
    html = answer_tab.answer_html(_trace(generation=gen))
    summary = html.split("Technical details", 1)[0]
    assert "Failed during retrieval" in summary and "category other" in summary
    assert "secret detail" not in summary


def test_old_traces_keep_their_not_recorded_messages():
    assert answer_tab.NOT_RECORDED_QUERY in answer_tab.answer_html(
        {"question": "q", "trace_version": 1}
    )
    assert answer_tab.RETRIEVAL_ONLY in answer_tab.answer_html(
        {"question": "q", "trace_version": 2}
    )


# --- Knowledge -----------------------------------------------------------------------------------


def _payload(doc, index, title, url, content_type="blog", status="ok", date="2026-01-01"):
    return {
        "document_id": doc,
        "chunk_index": index,
        "title": title,
        "url": url,
        "content_type": content_type,
        "published_date": date if status == "ok" else None,
        "published_date_status": status,
        "heading_path": f"{title} > part {index}",
        "text": f"text {index}",
    }


def _corpus():
    return knowledge.build_corpus(
        [
            _payload("a", 0, "Complete", "https://x.test/a"),
            _payload("a", 1, "Complete", "https://x.test/a"),
            _payload("b", 0, "Untrusted", "https://x.test/b", status="untrusted"),
            _payload("c", 0, "", "https://x.test/c", status="not_extracted"),
            _payload("n", 0, "Menu", None, content_type="navigation"),
        ]
    )


def test_store_label_never_shows_a_path():
    assert (
        knowledge.store_label(r"C:\Users\someone\AppData\store\qdrant-dated-v4")
        == "qdrant-dated-v4"
    )
    assert knowledge.store_label("/home/someone/data/qdrant") == "qdrant"
    assert knowledge.store_label(None) == "Qdrant server"
    identity = {
        "site_id": "s",
        "collection": "kb",
        "mode": "embedded",
        "location": r"D:\private\someone\qdrant-dated-v4",
    }
    html = knowledge.summary_html(_corpus(), identity)
    assert "qdrant-dated-v4" in html and "someone" not in html and "D:" not in html


def test_metadata_issues_are_exact_and_filterable():
    corpus = _corpus()
    assert knowledge.metadata_issues(corpus.documents["a"]) == []
    assert knowledge.metadata_issues(corpus.documents["b"]) == ["untrusted date"]
    assert knowledge.metadata_issues(corpus.documents["c"]) == ["no title", "date not extracted"]
    assert knowledge.metadata_issues(corpus.documents["n"]) == []  # navigation needs no URL
    counts = knowledge.metadata_counts(corpus)
    assert counts["documents"] == 2 and counts["untrusted date"] == 1
    missing = knowledge.documents_frame(corpus, metadata=knowledge.METADATA_MISSING)
    complete = knowledge.documents_frame(corpus, metadata=knowledge.METADATA_COMPLETE)
    assert set(missing["document id"]) == {"b", "c"}
    assert set(complete["document id"]) == {"a", "n"}
    html = knowledge.documents_html(knowledge.documents_frame(corpus))
    assert "untrusted date" in html and "complete" in html and "date status" not in html


def test_chunks_are_readable_with_technical_details_apart():
    doc = _corpus().documents["a"]
    readable = knowledge.chunks_frame(doc)
    assert list(readable.columns) == knowledge.CHUNK_COLUMNS
    assert "heading path" not in readable.columns
    details = knowledge.chunk_details_frame(doc)
    assert list(details["heading path"]) == ["Complete > part 0", "Complete > part 1"]
    assert "text" not in details.columns
    card = knowledge.document_html(doc)
    assert "Metadata" in card and "complete" in card and "Document id" in card
