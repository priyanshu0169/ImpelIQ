"""Unit tests for the deterministic building blocks (no models, no network)."""

from __future__ import annotations

import math

import pytest

from shopsage.api.errors import RateLimited, ServiceUnavailable
from shopsage.api.rate_limit import ConcurrencyGuard, TokenBucket
from shopsage.documents import create_document, normalize_text
from shopsage.evaluation.metrics import keyword_matcher, ndcg, reciprocal_rank, url_matcher
from shopsage.ingestion.chunking import chunk_document, split_oversized, tail_overlap
from shopsage.ingestion.sparse import Bm25Encoder
from shopsage.rag.context import build_context, diversify, to_sources
from shopsage.rag.models import RetrievedChunk
from shopsage.rag.privacy import redact_personal_data
from shopsage.rag.retriever import reciprocal_rank_fusion
from shopsage.site_profile import Ingestion


def doc(text: str, title: str = "Page"):
    return create_document(
        site_id="s",
        source_id="web",
        source_type="website",
        reference="https://x.test/p",
        url="https://x.test/p",
        title=title,
        text=text,
    )


def chunk(cid: str, text: str = "", url: str | None = None, **extra) -> RetrievedChunk:
    return RetrievedChunk(id=cid, text=text or cid, url=url, title=extra.pop("title", cid), **extra)


# --- Documents -----------------------------------------------------------------------


def test_document_id_and_hash_are_stable_and_ignore_cosmetic_whitespace():
    a = doc("Hello world\n\n\n\nBye")
    b = doc("Hello world\n\nBye")
    assert a.id == b.id and a.content_hash == b.content_hash
    assert normalize_text("a​b  c\r\n") == "ab c"


def test_document_without_text_is_rejected():
    with pytest.raises(ValueError):
        doc("   ")


# --- Chunking ------------------------------------------------------------------------


def test_chunking_splits_on_headings_and_tracks_the_heading_path():
    text = "Intro paragraph.\n\n## Returns\nYou have 30 days.\n\n### Exceptions\nSale items are final.\n\n## Shipping\nShips in 3 days."
    settings = Ingestion(max_chunk_characters=2000, min_chunk_characters=0, overlap_characters=0)
    chunks = chunk_document(doc(text), settings)
    assert [c.heading_path for c in chunks] == [
        [],
        ["Returns"],
        ["Returns", "Exceptions"],
        ["Shipping"],
    ]
    assert "30 days" in chunks[1].body
    assert chunks[1].embedding_text(doc(text)).startswith("Page > Returns")


def test_chunking_respects_the_size_limit_and_carries_overlap():
    sentences = " ".join(f"Sentence number {i} is here." for i in range(60))
    settings = Ingestion(max_chunk_characters=300, min_chunk_characters=0, overlap_characters=60)
    chunks = chunk_document(doc(sentences), settings)
    assert len(chunks) > 3
    assert all(len(c.body) <= 300 + 60 for c in chunks)
    # The start of each chunk repeats the end of the previous one.
    assert chunks[1].body.split(".")[0] in chunks[0].body


def test_tiny_final_chunk_is_merged():
    settings = Ingestion(
        max_chunk_characters=200,
        min_chunk_characters=50,
        overlap_characters=0,
        split_on_heading_level=2,
    )
    chunks = chunk_document(doc("## A\n" + "x " * 50 + "\n\n## B\nshort"), settings)
    assert len(chunks) == 1 and "short" in chunks[0].body


def test_split_oversized_keeps_closing_quotes_and_hard_splits_giants():
    parts = split_oversized('He said "Stop." Then left. ' * 3, 30)
    assert all(len(p) <= 30 for p in parts)
    # The closing quote stays attached to its sentence; it never starts a new piece.
    assert all(not p.startswith('"') for p in parts) and any('"Stop."' in p for p in parts)
    assert split_oversized("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]
    assert tail_overlap("First sentence. Second one here.", 20) == "Second one here."


# --- BM25 sparse vectors -------------------------------------------------------------


def test_bm25_is_stable_stems_and_drops_stopwords():
    encoder = Bm25Encoder()
    assert encoder.tokens("The Services and servicing") == ["servic", "servic"]
    assert Bm25Encoder.index_of("servic") == Bm25Encoder.index_of("servic")
    vector = encoder.encode_document("cloud cloud cloud migration")
    weights = dict(zip(vector.indices, vector.values, strict=True))
    assert weights[Bm25Encoder.index_of("cloud")] > weights[Bm25Encoder.index_of("migrat")]
    assert encoder.encode_query("the and of").indices == []


# --- Metrics ---------------------------------------------------------------------------


def test_mrr_and_ndcg_by_hand():
    chunks = [chunk("a", "nothing"), chunk("b", "the 2015 founding"), chunk("c", "2015 again")]
    match = keyword_matcher("2015")
    assert reciprocal_rank(chunks, match) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg(chunks, match, k=10) == pytest.approx(expected)
    assert reciprocal_rank(chunks, keyword_matcher("absent")) == 0.0


def test_url_matcher_accepts_navigation_links():
    nav = chunk(
        "n", "- [AI](https://x.test/services/artificial-intelligence/)", content_type="navigation"
    )
    page = chunk("p", "text", url="https://x.test/services/cloud-services/")
    match = url_matcher(["/services/artificial-intelligence"])
    assert match(nav) and not match(page)


# --- Context, fusion, citations ------------------------------------------------------------


def test_diversify_caps_chunks_per_page_and_drops_duplicates():
    chunks = [chunk(str(i), f"text {i}", url="https://x.test/a") for i in range(4)]
    chunks.append(chunk("dup", "text 0", url="https://x.test/b"))
    kept = diversify(chunks, max_per_source=2)
    assert [c.id for c in kept] == ["0", "1"]


def test_context_budget_cuts_at_chunk_boundaries_but_keeps_the_best():
    chunks = [chunk("a", "A" * 500), chunk("b", "B" * 500)]
    context, used = build_context(chunks, max_characters=100)
    assert [c.id for c in used] == ["a"] and context.startswith("[1] a")
    context, _ = build_context([chunk("p", "Only $1,299.00 today")], 1000)
    assert "$" not in context


def test_sources_skip_navigation_and_deduplicate():
    chunks = [
        chunk("1", url="https://x.test/a"),
        chunk("2", url="https://x.test/a"),
        chunk("3", content_type="navigation"),
        chunk("4", url="https://x.test/b"),
    ]
    assert [s.url for s in to_sources(chunks, 3)] == ["https://x.test/a", "https://x.test/b"]


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([[chunk("a"), chunk("b")], [chunk("b"), chunk("c")]])
    assert fused[0].id == "b"
    assert {c.id for c in fused} == {"a", "b", "c"}


# --- Privacy ---------------------------------------------------------------------------------


def test_redaction_removes_email_card_phone_but_not_urls():
    text, removed = redact_personal_data(
        "Mail me at jo@example.com, card 4111 1111 1111 1111, call +44 20 7946 0958, see https://x.test/p/4111111111111111"
    )
    assert "jo@example.com" not in text and "4111 1111" not in text and "7946" not in text
    assert "https://x.test/p/4111111111111111" in text
    assert removed == ["email", "payment card", "phone number"]
    assert redact_personal_data("Order 1234567890123 shipped")[1] == []  # fails Luhn


# --- Rate limiting -------------------------------------------------------------------------


def test_token_bucket_refuses_when_empty():
    bucket = TokenBucket(capacity=2, window_seconds=60)
    assert bucket.take("ip").allowed and bucket.take("ip").allowed
    refused = bucket.take("ip")
    assert not refused.allowed and refused.retry_after >= 1
    assert bucket.take("other-ip").allowed


def test_concurrency_guard_distinguishes_client_and_service_limits():
    guard = ConcurrencyGuard(max_per_client=1, max_total=2)
    release = guard.acquire("a")
    with pytest.raises(RateLimited):
        guard.acquire("a")
    guard.acquire("b")
    with pytest.raises(ServiceUnavailable):
        guard.acquire("c")
    release()
    release()  # releasing twice is harmless
    guard.acquire("c")


# --- Conversation stores ---------------------------------------------------------------------


async def test_sqlite_store_keeps_newest_turns_and_survives_reopen(tmp_path):
    from shopsage.conversation.store import SqliteConversationStore

    path = tmp_path / "history.sqlite3"
    store = SqliteConversationStore(path, idle_timeout_seconds=3600, max_stored=3)
    await store.append(
        "site", "c1", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    )
    await store.append(
        "site", "c1", [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]
    )
    await store.close()

    reopened = SqliteConversationStore(path, idle_timeout_seconds=3600, max_stored=3)
    assert [t["content"] for t in await reopened.history("site", "c1", 10)] == ["b", "c", "d"]
    assert await reopened.history("other-site", "c1", 10) == []  # tenancy
    await reopened.close()
