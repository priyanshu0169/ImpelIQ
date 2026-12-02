"""
Date-aware retrieval for "latest" / "upcoming" questions.

The pure parts first (detection, ordering, notes - no models), then the whole pipeline
offline: a fake website with dated pages is crawled into a snapshot and Qdrant, and
recency questions go through the real retriever with the fake models from conftest.py.
"""

from __future__ import annotations

import json
import re
from datetime import date
from types import SimpleNamespace

import httpx
import pytest

import shopsage.ingestion.pipeline as pipeline_module
from shopsage.ingestion.pipeline import IngestionPipeline
from shopsage.ingestion.snapshots import MANIFEST, SnapshotWriter, load_snapshot
from shopsage.rag.context import build_context
from shopsage.rag.models import RetrievedChunk
from shopsage.rag.recency import (
    RECENCY_QUERY,
    RecencyContext,
    SectionCoverage,
    describe_item,
    detect_recency,
    order_by_date,
    recency_note,
    uninformative,
    with_substance,
)
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.scraper import WebsiteCrawler
from shopsage.settings import PROJECT_ROOT
from shopsage.site_profile import ClassifyRule, ContentSection, DateRange, load_site_profile
from shopsage.vector_store import KnowledgeStore

TODAY = date(2026, 11, 2)

NEWS = ContentSection(
    id="news", label="news articles", url_pattern="/news/", query_terms=["news\\b"]
)
BLOG = ContentSection(
    id="blog", label="blog posts", url_pattern="/blog/", query_terms=["blogs?\\b", "posts?\\b"]
)
CASES = ContentSection(
    id="casestudy",
    label="case studies",
    url_pattern="/casestudy/",
    query_terms=["case stud"],
    dates_reliable=False,
)
EVENTS = ContentSection(
    id="event",
    label="events",
    url_pattern="/event/",
    query_terms=["events?\\b", "conferences?\\b"],
    date_field="event_start",
)
WEBINARS = ContentSection(
    id="webinar",
    label="webinars",
    url_pattern="/webinar/",
    query_terms=["webinars?\\b"],
    dates_reliable=False,
    session_date_field="webinar_session",
)
SECTIONS = [NEWS, BLOG, CASES, EVENTS]


def chunk(
    cid: str, section: str | None = None, score: float | None = 8.0, **dates
) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid, document_id=cid, text=f"text {cid}", title=cid, url=f"https://x.test/{cid}",
        section=section, rerank_score=score, **dates,
    )  # fmt: skip


def context_for(*sections: ContentSection, coverage=()) -> RecencyContext:
    intent = detect_recency("latest " + " ".join(s.label for s in sections), [*SECTIONS, WEBINARS])
    assert intent is not None
    return RecencyContext(intent=intent, today=TODAY, coverage=list(coverage))


# --- Detection: only explicit recency questions are affected ---------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "When was Acme Learning founded?",
        "What did Acme Learning announce with Sample AI?",
        "Tell me about your case studies in healthcare",
        "Do you have a blog?",
        "What events did Acme Learning attend in 2025?",  # past tense: not about upcoming events
        "Who is attending the board meeting?",  # no event section named
        "Do you build new platforms for publishers?",  # "new" alone is not recency
        "Where can I find your case studies?",
    ],
)
def test_ordinary_questions_are_not_recency_questions(question):
    assert detect_recency(question, SECTIONS) is None


@pytest.mark.parametrize(
    ("question", "mode", "sections"),
    [
        ("What are the latest case studies?", "latest", ["casestudy"]),
        ("Show me your most recent blog posts", "latest", ["blog"]),
        ("Any newest news?", "latest", ["news"]),
        ("What's new at Acme?", "latest", ["news", "blog"]),  # none named: the reliable ones
        ("What has been published recently?", "latest", ["news", "blog"]),
        ("Which events is Acme Learning attending?", "upcoming", ["event"]),
        ("What are the upcoming conferences?", "upcoming", ["event"]),
        ("Anything upcoming?", "upcoming", ["event"]),
        ("Latest news and blog posts?", "latest", ["news", "blog"]),
    ],
)
def test_recency_questions_name_their_sections(question, mode, sections):
    intent = detect_recency(question, SECTIONS)
    assert intent is not None and intent.mode == mode
    assert [s.id for s in intent.sections] == sections


def test_no_sections_configured_means_no_recency():
    assert detect_recency("What are the latest case studies?", []) is None


# --- Ordering: relevance gates, the date orders ------------------------------------------------


def test_relevant_dated_items_come_first_newest_first():
    recency = context_for(BLOG)
    chunks = [
        chunk("old", "blog", 9, published_date="2019-03-01"),
        chunk("about", None, 9),
        chunk("new", "blog", 6, published_date="2026-10-13"),
        chunk("mid", "blog", 7, published_date="2026-09-01"),
    ]
    assert [c.id for c in order_by_date(chunks, recency, 5.0)] == ["new", "mid", "old", "about"]


def test_newer_never_beats_relevant():
    recency = context_for(BLOG)
    chunks = [
        chunk("relevant-old", "blog", 9, published_date="2020-01-01"),
        chunk("barely-relevant-new", "blog", 4, published_date="2026-10-30"),
    ]
    # Below the recency relevance floor the date does not count: relevance order is kept.
    ordered = order_by_date(chunks, recency, 5.0)
    assert [c.id for c in ordered] == ["relevant-old", "barely-relevant-new"]


def test_undated_items_are_not_given_a_date_order():
    recency = context_for(CASES)
    chunks = [
        chunk("undated-a", "casestudy", 9),
        chunk("dated", "casestudy", 6, published_date="2026-09-24"),
        chunk("undated-b", "casestudy", 10),
    ]
    # Dated first; the undated keep their relevance order behind them, unranked by date.
    assert [c.id for c in order_by_date(chunks, recency, 5.0)] == [
        "dated",
        "undated-a",
        "undated-b",
    ]


def test_other_sections_are_not_promoted():
    recency = context_for(CASES)
    chunks = [
        chunk("news", "news", 9, published_date="2026-10-30"),
        chunk("case", "casestudy", 6, published_date="2026-01-01"),
    ]
    assert [c.id for c in order_by_date(chunks, recency, 5.0)] == ["case", "news"]


def test_upcoming_events_come_first_soonest_first_then_past_newest_first():
    intent = detect_recency("Which upcoming events?", SECTIONS)
    recency = RecencyContext(intent=intent, today=TODAY)
    chunks = [
        chunk("march", "event", 8, event_start_date="2026-03-10"),
        chunk("next-year", "event", 8, event_start_date="2027-02-01"),
        chunk("today", "event", 8, event_start_date="2026-11-02"),
        chunk("october", "event", 8, event_start_date="2026-10-07"),
        chunk("december", "event", 8, event_start_date="2026-12-03"),
    ]
    ordered = [c.id for c in order_by_date(chunks, recency, 5.0)]
    assert ordered == ["today", "december", "next-year", "october", "march"]


def test_event_order_uses_the_start_date_not_the_publication_date():
    intent = detect_recency("upcoming events", SECTIONS)
    recency = RecencyContext(intent=intent, today=TODAY)
    chunks = [
        chunk(
            "published-late", "event", 8, published_date="2026-10-30", event_start_date="2026-03-10"
        ),
        chunk(
            "published-early",
            "event",
            8,
            published_date="2026-01-01",
            event_start_date="2026-12-03",
        ),
        chunk("no-start", "event", 8, published_date="2026-10-31"),
    ]
    ordered = [c.id for c in order_by_date(chunks, recency, 5.0)]
    assert ordered == ["published-early", "published-late", "no-start"]


# --- What the answering model is told -----------------------------------------------------------


def test_note_reports_complete_coverage_plainly():
    coverage = [SectionCoverage(BLOG, total=273, dated=273, published=273)]
    note = recency_note(context_for(BLOG, coverage=coverage))
    assert "today is 2026-11-02" in note and "blog posts: all 273 have a publication date" in note


def test_note_warns_when_most_items_have_no_date():
    coverage = [SectionCoverage(CASES, total=62, dated=10, published=10)]
    note = recency_note(context_for(CASES, coverage=coverage))
    assert "only 10 of 62 have a publication date" in note and "could be newer or older" in note
    assert "most recent dated case studies, not the newest overall" in note
    # Undated items are not to be dropped, only labelled.
    assert "Relevant undated ones may still be mentioned" in note


def test_note_says_when_no_event_is_upcoming():
    intent = detect_recency("upcoming events", SECTIONS)
    none = RecencyContext(intent, TODAY, [SectionCoverage(EVENTS, total=9, sessions=9)])
    note = recency_note(none)
    assert "none start on or after 2026-11-02" in note
    assert "no upcoming events are listed" in note and "past events" in note
    some = RecencyContext(intent, TODAY, [SectionCoverage(EVENTS, total=9, sessions=9, upcoming=2)])
    assert "2 start on or after 2026-11-02" in recency_note(some)


def test_the_legend_defines_every_date_label():
    note = recency_note(context_for(WEBINARS))
    assert "Publication date: when the item was published" in note
    assert "Event start date / Webinar session date: when the event or session takes place" in note
    assert "never call a past one upcoming" in note
    assert "never call a webinar new or recent because of its session date" in note
    assert '"unknown" means there is no reliable date: never guess one' in note
    assert "do not skip one to include a later one" in note


FIVE = "present the newest few relevant ones, up to five, newest first - not only the single newest"


def test_a_latest_question_asks_for_the_newest_few_not_one():
    """Observed live: "What is the latest news?" was answered with one of eight items."""
    assert FIVE in recency_note(context_for(NEWS))
    upcoming = detect_recency("Which upcoming events will you attend?", SECTIONS)
    assert upcoming is not None and upcoming.mode == "upcoming"
    assert FIVE not in recency_note(RecencyContext(intent=upcoming, today=TODAY))


def test_the_offering_instruction_appears_only_when_an_offering_is_named():
    plain = recency_note(context_for(NEWS))
    named = recency_note(context_for(NEWS), ["lumi'k"])
    assert "Asked about" not in plain
    assert (
        "- Asked about lumi'k: include every listed item whose excerpt mentions lumi'k, newest "
        "first, even if that is more than five. Do not present an item as related to lumi'k "
        "unless its excerpt says so." in named
    )
    # Everything else in the legend is the same.
    assert "\n".join(line for line in named.splitlines() if "Asked about" not in line) == plain


def test_latest_news_excerpts_stay_newest_first_under_the_five_item_rule():
    days = ["2026-10-07", "2026-09-15", "2026-10-08", "2025-12-04", "2026-03-18", "2026-01-27"]
    news = [chunk(f"n{i}", "news", published_date=day) for i, day in enumerate(days)]
    recency = context_for(NEWS)
    context, used = build_context(order_by_date(news, recency, 5.0), 16_000, recency, SECTIONS)
    shown = [
        line.split(": ")[1] for line in context.splitlines() if line.startswith("Publication date:")
    ]
    assert shown == sorted(days, reverse=True) and len(used) == 6
    assert FIVE in context.split("\n[1]")[0]  # in the legend above the excerpts


# --- Labelled dates: publication, event start and webinar session never mix -------------------

SECTIONS_WITH_WEBINARS = [*SECTIONS, WEBINARS]


def test_publication_and_session_dates_are_labelled_separately():
    webinar = chunk("w", "webinar", published_date="2026-09-18", webinar_session_date="2026-10-14")
    lines = describe_item(webinar, SECTIONS_WITH_WEBINARS)
    assert lines == ["Publication date: 2026-09-18", "Webinar session date: 2026-10-14"]
    event = chunk("e", "event", published_date="2026-09-02", event_start_date="2026-10-07")
    assert describe_item(event, SECTIONS_WITH_WEBINARS) == [
        "Publication date: 2026-09-02",
        "Event start date: 2026-10-07",
    ]


def test_an_unknown_publication_date_is_never_filled_in():
    # Only the session date is known: it must not appear as the publication date.
    webinar = chunk("w", "webinar", webinar_session_date="2023-11-21")
    recency = context_for(WEBINARS)
    lines = describe_item(webinar, SECTIONS_WITH_WEBINARS, recency)
    assert "Publication date: unknown" in lines
    assert "Webinar session date: 2023-11-21 (past)" in lines
    assert not any(line.startswith("Publication date: 2023") for line in lines)
    # Outside a recency question, an unknown date is simply not mentioned.
    assert describe_item(webinar, SECTIONS_WITH_WEBINARS) == ["Webinar session date: 2023-11-21"]


def test_a_past_webinar_is_past_and_a_future_one_upcoming():
    recency = context_for(WEBINARS)
    old = chunk("old", "webinar", webinar_session_date="2023-11-21")
    later = chunk("later", "webinar", webinar_session_date="2026-12-03")
    today = chunk("today", "webinar", webinar_session_date=TODAY.isoformat())
    assert "Webinar session date: 2023-11-21 (past)" in describe_item(
        old, SECTIONS_WITH_WEBINARS, recency
    )
    assert "Webinar session date: 2026-12-03 (upcoming)" in describe_item(
        later, SECTIONS_WITH_WEBINARS, recency
    )
    assert "Webinar session date: 2026-11-02 (upcoming)" in describe_item(
        today, SECTIONS_WITH_WEBINARS, recency
    )


def test_a_session_date_never_makes_a_webinar_latest():
    # "Latest" orders webinars by publication date. A session last week, with no known
    # publication date, does not jump ahead of a webinar published recently.
    recency = context_for(WEBINARS)
    chunks = [
        chunk("session-only", "webinar", 9, webinar_session_date="2026-10-28"),
        chunk("published", "webinar", 7, published_date="2026-01-21"),
    ]
    assert [c.id for c in order_by_date(chunks, recency, 5.0)] == ["published", "session-only"]


def test_upcoming_webinars_are_ordered_by_session_date():
    intent = detect_recency("Are there any upcoming webinars?", SECTIONS_WITH_WEBINARS)
    assert intent is not None and intent.mode == "upcoming"
    assert [s.id for s in intent.sections] == ["webinar"]
    recency = RecencyContext(intent, TODAY)
    chunks = [
        chunk(
            "past-new", "webinar", 8, published_date="2026-10-30", webinar_session_date="2026-10-14"
        ),
        chunk(
            "future", "webinar", 8, published_date="2026-01-01", webinar_session_date="2026-12-03"
        ),
        chunk("no-session", "webinar", 8, published_date="2026-10-31"),
    ]
    ordered = [c.id for c in order_by_date(chunks, recency, 5.0)]
    assert ordered == ["future", "past-new", "no-session"]


def test_no_upcoming_webinar_is_reported_as_such():
    intent = detect_recency("What is the next webinar?", SECTIONS_WITH_WEBINARS)
    assert intent is not None and intent.mode == "upcoming"
    coverage = [SectionCoverage(WEBINARS, total=20, dated=15, published=3, sessions=15)]
    note = recency_note(RecencyContext(intent, TODAY, coverage))
    assert "15 of 20 have a known date; none have a session on or after 2026-11-02" in note
    assert "no upcoming webinars are listed" in note


def test_the_context_labels_every_item_for_a_recency_question():
    recency = context_for(CASES)
    dated = chunk("dated", "casestudy", published_date="2026-09-24")
    undated = chunk("undated", "casestudy")
    service = chunk("service", None, published_date="2026-03-01")  # CMS date of an evergreen page

    context, _ = build_context([dated, undated, service], 10_000, recency, SECTIONS)
    assert context.startswith("About the dates below (today is 2026-11-02):")
    assert (
        "[1] dated\nSource: https://x.test/dated\nContent type: case studies\n"
        "Publication date: 2026-09-24\nExcerpt:\ntext dated"
    ) in context
    assert "[2] undated\nSource: https://x.test/undated\nContent type: case studies\n" in context
    assert "Publication date: unknown\nExcerpt:\ntext undated" in context
    # An evergreen page's CMS date is not presented as a publication date.
    assert (
        "[3] service\nSource: https://x.test/service\nContent type: web page\n"
        "Publication date: unknown\nExcerpt:\ntext service"
    ) in context


def test_dated_content_keeps_labelled_dates_in_ordinary_questions():
    dated = chunk("dated", "casestudy", published_date="2026-09-24")
    service = chunk("service", None, published_date="2026-03-01")
    context, _ = build_context([dated, service], 10_000, None, SECTIONS)
    assert context == (
        "[1] dated\nSource: https://x.test/dated\nPublication date: 2026-09-24\ntext dated\n\n"
        "[2] service\nSource: https://x.test/service\ntext service"
    )


def test_every_ranked_item_reaches_the_context_of_a_recency_question():
    # Eight full-size chunks overflow the default 16,000-character budget; for a list of
    # recent items each one's introduction is kept instead, so none is silently dropped.
    recency = context_for(BLOG)
    long = [
        chunk(f"post{i}", "blog", published_date=f"2026-10-{10 + i:02d}").model_copy(
            update={"text": "A sentence about the post. " * 90}
        )
        for i in range(8)
    ]
    _, used_ordinary = build_context(long, 16_000, None, SECTIONS)
    assert len(used_ordinary) < 8  # the problem: only the first items fit
    context, used = build_context(long, 16_000, recency, SECTIONS)
    assert len(used) == 8 and context.count("[...]") == 8


def test_ordinary_context_is_unchanged_for_pages_without_dates():
    context, _ = build_context([chunk("about", None)], 10_000)
    assert context == "[1] about\nSource: https://x.test/about\ntext about"


# --- Representative chunks: an item is never shown by a bare heading ---------------------------

# Observed live: acme-learning.example/event/atd-2026 as stored. Its first chunk is short, but names the
# event, its dates and place; its second is a lone heading; its third never names the event.
ATD_TITLE = "Redefining Publishing with AI. Digital-First. Inclusive. Built for Efficiency."
ATD_OPENING = [
    f"# {ATD_TITLE}\n\n- Home\n- Events\n- ATD 2026\n\n#### ATD 2026\n\n"
    "May 17–20, 2026\n\nLos Angeles, CA, USA",
    "## Contact Us",
    "## Empowering Publishers with AI-Driven Innovation\n\n"
    + "Acme Learning’s AI-powered publishing solutions accelerate time-to-market. " * 6,
]
BARE_TITLE = "# Digital Asset Management\n\n- Home\n- Blog\n- Digital Asset Management"


class OpeningChunks:
    """Stored chunks, filtered by the fields with_substance asks for."""

    def __init__(self, documents: dict[str, list[str]]):
        self.payloads = [
            {
                "document_id": document,
                "chunk_index": index,
                "text": text,
                "title": f"title of {document}",
                "url": f"https://x.test/{document}",
                "heading_path": text.splitlines()[0].lstrip("# "),
            }  # fmt: skip
            for document, texts in documents.items()
            for index, text in enumerate(texts)
        ]
        self.requests: list[dict] = []

    @staticmethod
    def site_filter(site_id: str, **conditions) -> dict:
        return conditions

    async def scroll_points(self, conditions: dict, payload: bool = True):
        self.requests.append(conditions)
        for row in self.payloads:
            if all(
                row[key] in (v if isinstance(v, list) else [v]) for key, v in conditions.items()
            ):
                yield SimpleNamespace(id=f"{row['document_id']}#{row['chunk_index']}", payload=row)


def stored(document: str, index: int, text: str, **fields) -> RetrievedChunk:
    return RetrievedChunk(
        id=f"{document}#{index}", document_id=document, text=text, title=ATD_TITLE,
        url=f"https://acme-learning.example/event/{document}", section="event",
        published_date="2026-05-17", event_start_date="2026-05-17", **fields,
    )  # fmt: skip


def test_bare_headings_are_uninformative_and_dated_lines_are_not():
    assert uninformative("## Contact Us")
    assert uninformative(BARE_TITLE)
    assert uninformative("- Home\n- Newsroom\n- A title\n\n#### Date: May 1\n\n-\n-")
    assert not uninformative(ATD_OPENING[0])  # short, but names the event and its dates
    assert not uninformative("Short, but a real sentence.")
    assert not uninformative("## Heading\n" + "- item\n" * 40)  # long: real content


async def test_the_atd_2026_event_keeps_the_chunk_that_names_it():
    """The old rule swapped every short first chunk for the second one: "## Contact Us"."""
    store = OpeningChunks({"atd-2026": ATD_OPENING})
    first = stored("atd-2026", 0, ATD_OPENING[0])
    [kept] = await with_substance(store, "site", [first], else_second=True)
    assert kept == first
    assert store.requests == []  # nothing uninformative: the store is not even asked


async def test_an_atd_2026_contact_us_excerpt_is_replaced_by_its_introduction():
    store = OpeningChunks({"atd-2026": ATD_OPENING})
    contact = stored("atd-2026", 1, "## Contact Us", rerank_score=7.0, retrieval_score=0.4)
    [shown] = await with_substance(store, "site", [contact])
    assert shown.id == "atd-2026#0" and shown.text == ATD_OPENING[0]
    # Only the excerpt changed: the item's title, URL, dates and scores are its own.
    assert (shown.title, shown.url, shown.section) == (contact.title, contact.url, "event")
    assert (shown.published_date, shown.event_start_date) == ("2026-05-17", "2026-05-17")
    assert (shown.rerank_score, shown.retrieval_score) == (7.0, 0.4)

    recency = RecencyContext(
        intent=detect_recency("Which events is Acme attending?", SECTIONS), today=TODAY
    )
    context, _ = build_context([shown], 10_000, recency, SECTIONS)
    assert "ATD 2026" in context and "May 17–20, 2026" in context
    assert "Event start date: 2026-05-17 (past)" in context


async def test_a_bare_title_is_still_replaced_by_the_next_informative_chunk():
    store = OpeningChunks({"post": [BARE_TITLE, "## Contact Us", ATD_OPENING[2]]})
    [shown] = await with_substance(store, "site", [stored("post", 0, BARE_TITLE)])
    assert shown.id == "post#2" and shown.text == ATD_OPENING[2]
    assert shown.heading_path == "Empowering Publishers with AI-Driven Innovation"


async def test_without_an_informative_chunk_nothing_is_invented():
    store = OpeningChunks({"empty": ["# The Digital Imperative", "## Register now"]})
    first = stored("empty", 0, "# The Digital Imperative")
    # The date scan's first chunk: replaced by the second, as before this check existed.
    [scanned] = await with_substance(store, "site", [first], else_second=True)
    assert scanned.id == "empty#1" and scanned.text == "## Register now"
    # Any other chunk is kept as it is.
    [kept] = await with_substance(store, "site", [first])
    assert kept == first


async def test_a_chunk_of_another_document_is_never_used():
    store = OpeningChunks({"empty": ["# The Digital Imperative"], "atd-2026": ATD_OPENING})
    first = stored("empty", 0, "# The Digital Imperative")
    [kept] = await with_substance(store, "site", [first], else_second=True)
    assert kept == first
    assert store.requests == [{"document_id": ["empty"], "chunk_index": [0, 1, 2, 3]}]


# --- The whole pipeline, offline --------------------------------------------------------------

ORIGIN = "https://example.test"


def og(value: str) -> str:
    return f'<meta property="article:published_time" content="{value}">'


def ld(value: str, kind: str = "WebPage") -> str:
    data = {"@graph": [{"@type": kind, "datePublished": value}]}
    return f'<script type="application/ld+json">{json.dumps(data)}</script>'


def page(title: str, body: str, head: str = "") -> str:
    return (
        f"<!doctype html><html lang='en'><head><title>{title}</title>{head}</head>"
        f"<body><nav><a href='/'>Home</a></nav><main><h1>{title}</h1>{body}</main></body></html>"
    )


FILLER = "It explains the work in detail for readers who want the whole story of the project. " * 3

PAGES = {
    "/": page(
        "Home",
        "<p>Acme Consulting writes about cloud and publishing. "
        + " ".join(
            f"<a href='{path}'>{path}</a>"
            for path in (
                "/about/",
                "/blog/old-post/",
                "/blog/new-post/",
                "/blog/mid-post/",
                "/news/award/",
                "/casestudy/migrated/",
                "/casestudy/dated/",
                "/event/past-fair/",
                "/event/future-summit/",
                "/webinar/old-session/",
                "/webinar/future-session/",
            )
        )  # fmt: skip
        + "</p>",
    ),
    "/about/": page(
        "About us",
        "<p>Acme Consulting was founded in 2009 by Jane Rivera in Lisbon. " + FILLER + "</p>",
        ld("2026-03-01T00:00:00+00:00"),
    ),
    "/blog/old-post/": page(
        "Cloud blog post from 2019",
        "<p>This blog post covers cloud migration basics. " + FILLER + "</p>",
        og("2019-03-01T10:00:00+00:00"),
    ),
    "/blog/new-post/": page(
        "Enterprise learning blog post",
        "<p>This blog post covers enterprise learning at speed. " + FILLER + "</p>",
        # 00:30 in India is still October 12 in UTC: the page's own date must be kept.
        og("2026-10-13T00:30:00+05:30"),
    ),
    "/blog/mid-post/": page(
        "Automation blog post",
        "<p>This blog post covers healthcare automation. " + FILLER + "</p>",
        ld("2026-09-01T09:00:00+00:00", "BlogPosting"),
    ),
    "/news/award/": page(
        "Acme wins an award",
        "<p>This news article announces an award for Acme. " + FILLER + "</p>",
        og("2026-10-08T12:00:00+00:00"),
    ),
    "/casestudy/migrated/": page(
        "Case study: a migrated project",
        "<p>This case study describes a publishing platform. " + FILLER + "</p>",
        ld("2025-10-30T08:00:00+00:00"),  # inside the migration window
    ),
    "/casestudy/dated/": page(
        "Case study: an AI discovery project",
        "<p>This case study describes AI discovery for a publisher. " + FILLER + "</p>",
        ld("2026-09-24T08:00:00+00:00"),
    ),
    "/event/past-fair/": page(
        "Book fair events",
        "<div class='meet-content'><div>March 10–12, 2026</div></div>"
        "<p>Acme will attend these events in London. " + FILLER + "</p>",
        ld("2026-09-02T07:00:00+00:00"),  # published long after the event
    ),
    "/event/future-summit/": page(
        "Publishing summit events",
        "<div class='meet-content'><div>December 3–5, 2026</div></div>"
        "<p>Acme will attend these events in Frankfurt. " + FILLER + "</p>",
        ld("2026-08-01T07:00:00+00:00"),
    ),
    "/webinar/old-session/": page(
        "Learning webinars from 2023",
        "<div class='webinar-detail-box'><div class='d-flex'>"
        "<div class='w-100'>Tuesday, November 21, 2023</div></div></div>"
        "<p>Acme hosts these webinars online for learning teams. " + FILLER + "</p>",
        ld("2025-10-30T08:00:00+00:00"),  # re-stamped by the migration: publication unknown
    ),
    "/webinar/future-session/": page(
        "Healthcare webinars in December",
        "<div class='webinar-detail-box'><div class='d-flex'>"
        "<div class='w-100'>Thursday, December 3, 2026</div></div></div>"
        "<p>Acme hosts these upcoming webinars online for healthcare. " + FILLER + "</p>",
        ld("2026-10-20T08:00:00+00:00"),
    ),
}


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/robots.txt":
        return httpx.Response(404)
    for candidate in (path, path if path.endswith("/") else path + "/"):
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
            "classify": [
                ClassifyRule(pattern="/blog/|/news/", content_type="blog"),
                ClassifyRule(pattern="/casestudy/|/event/|/webinar/", content_type="guide"),
            ],
            "max_pages": 20,
            "untrusted_date_ranges": [
                DateRange.model_validate(
                    {"from": "2025-10-27", "to": "2025-11-02", "reason": "migration"}
                )
            ],
            "event_date_selector": ".meet-content",
            "webinar_date_selector": ".webinar-detail-box .w-100",
        }
    )
    return base.model_copy(
        update={
            "identity": base.identity.model_copy(
                update={"site_id": "test", "company_name": "Acme Consulting"}
            ),
            "content": base.content.model_copy(
                update={"sources": [source], "sections": [*SECTIONS, WEBINARS]}
            ),
        }
    )


@pytest.fixture
async def world(settings, fake_models, profile, monkeypatch):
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
    pipeline = IngestionPipeline(profile, settings, store)
    report = await pipeline.run(snapshot=SnapshotWriter.start(settings.snapshot_path, "test"))
    assert report.sources[0].failures == 0
    retriever = AdvancedRetriever(store, profile, today=lambda: TODAY)
    yield {
        "store": store,
        "pipeline": pipeline,
        "retriever": retriever,
        "settings": settings,
        "sections": profile.content.sections,
    }
    await client.aclose()
    await store.close()


async def payloads(store) -> list[dict]:
    return [p.payload async for p in store.scroll_points(store.site_filter("test"), payload=True)]


def by_path(rows: list[dict], path: str) -> list[dict]:
    return [row for row in rows if row.get("url") == ORIGIN + path]


async def test_dates_reach_every_chunk_and_the_snapshot(world):
    rows = await payloads(world["store"])
    new_post = by_path(rows, "/blog/new-post")
    assert new_post and all(
        (r["section"], r["published_date"], r["published_date_source"])
        == ("blog", "2026-10-13", "article:published_time")
        for r in new_post
    )
    mid = by_path(rows, "/blog/mid-post")[0]
    assert (mid["published_date"], mid["published_date_source"]) == (
        "2026-09-01",
        "json-ld:datePublished",
    )
    migrated = by_path(rows, "/casestudy/migrated")[0]
    assert migrated["published_date"] is None and migrated["published_date_status"] == "untrusted"
    fair = by_path(rows, "/event/past-fair")[0]
    assert (fair["event_start_date"], fair["published_date"]) == ("2026-03-10", "2026-09-02")
    about = by_path(rows, "/about")[0]
    assert about["section"] is None and about["published_date"] == "2026-03-01"
    # A webinar's session date and publication date stay apart; a migrated one keeps an
    # unknown publication date even though its session date is known.
    future = by_path(rows, "/webinar/future-session")[0]
    assert (future["webinar_session_date"], future["published_date"]) == (
        "2026-12-03",
        "2026-10-20",
    )
    old = by_path(rows, "/webinar/old-session")[0]
    assert (old["webinar_session_date"], old["published_date"]) == ("2023-11-21", None)

    # The snapshot keeps the dates, including why one was refused...
    snapshot = load_snapshot(world["settings"].snapshot_path, "test")
    entries = {e["url"]: e for e in snapshot.manifest["documents"]}
    rejected = entries[ORIGIN + "/casestudy/migrated"]["metadata"]
    assert rejected["published_date_rejected"] == "2025-10-30T08:00:00+00:00"
    assert rejected["published_date_note"] == "migration"
    # ...and replaying it gives the same documents, dates included.
    replayed = {d.url: d async for d in snapshot.sources()[0].fetch()}
    assert replayed[ORIGIN + "/blog/new-post"].metadata["published_at"] == (
        "2026-10-13T00:30:00+05:30"
    )

    # Indexing that snapshot again changes nothing.
    again = (await world["pipeline"].run(sources=snapshot.sources())).sources[0]
    assert again.documents_processed == 0 and again.documents_metadata_updated == 0


def _strip_dates(snapshot) -> None:
    """Turn a snapshot into one written before dates were extracted."""
    manifest = snapshot.manifest
    for entry in manifest["documents"]:
        entry["metadata"] = {
            k: v
            for k, v in entry["metadata"].items()
            if not k.startswith(("published_", "event_", "webinar_"))
        }
    (snapshot.folder / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


async def test_old_snapshots_index_and_dates_arrive_without_rechunking(
    world, fake_models, tmp_path
):
    settings, store, pipeline = world["settings"], world["store"], world["pipeline"]
    dated = load_snapshot(settings.snapshot_path, "test")

    # A snapshot from before this feature: no date fields at all. Still indexes.
    old_root = tmp_path / "old"
    old_copy = old_root / "test" / dated.id
    old_copy.parent.mkdir(parents=True)
    __import__("shutil").copytree(dated.folder, old_copy)
    _strip_dates(load_snapshot(old_root, "test"))
    await pipeline.run(recreate=True, sources=load_snapshot(old_root, "test").sources())
    rows = await payloads(store)
    assert {r["published_date_status"] for r in rows} == {"not_extracted"}
    assert {r["published_date"] for r in rows} == {None}
    assert by_path(rows, "/blog/new-post")[0]["section"] == "blog"  # from the profile
    before = sorted((r["document_id"], r["chunk_index"], r["text"], r["headline"]) for r in rows)

    # Re-indexing the dated snapshot only writes the payload: no LLM, no embedding.
    calls = len(fake_models.calls)
    report = (await pipeline.run(sources=dated.sources())).sources[0]
    assert report.documents_processed == 0
    assert report.documents_metadata_updated == report.documents_seen - _navigation(rows)
    assert len(fake_models.calls) == calls
    rows = await payloads(store)
    after = sorted((r["document_id"], r["chunk_index"], r["text"], r["headline"]) for r in rows)
    assert after == before
    assert {r["published_date"] for r in by_path(rows, "/blog/new-post")} == {"2026-10-13"}

    # And back: a date that disappears is cleared, not left behind. (Embedded Qdrant drops
    # a key set to null; a Qdrant server stores null. Either way there is no date.)
    await pipeline.run(sources=load_snapshot(old_root, "test").sources())
    assert {r.get("published_date") for r in await payloads(store)} == {None}


def _navigation(rows: list[dict]) -> int:
    # Navigation documents carry no dates in either snapshot, so their payload is unchanged.
    return len({r["document_id"] for r in rows if r["content_type"] == "navigation"})


async def test_latest_blog_posts_come_newest_first(world):
    result = await world["retriever"].retrieve("What are the latest blog posts?")
    assert result.recency is not None and [s.id for s in result.recency.intent.sections] == ["blog"]
    blog = [c.url for c in result.chunks if c.section == "blog"]
    assert blog == [ORIGIN + p for p in ("/blog/new-post", "/blog/mid-post", "/blog/old-post")]
    assert result.chunks[0].url == ORIGIN + "/blog/new-post"
    assert result.recency.coverage[0].dated == result.recency.coverage[0].total == 3


async def test_latest_news_uses_the_news_section(world):
    result = await world["retriever"].retrieve("What is the latest news?")
    assert result.chunks[0].url == ORIGIN + "/news/award"
    assert result.chunks[0].published_date == "2026-10-08"


async def test_the_retrieval_log_keeps_both_the_recency_sections_and_their_timing(world, caplog):
    """Both used to be logged as "recency", and the timing overwrote the sections."""
    caplog.set_level("INFO", logger="shopsage.rag.retriever")
    await world["retriever"].retrieve("What is the latest news?")
    await world["retriever"].retrieve("When was Acme Consulting founded?")
    latest, ordinary = [r.fields for r in caplog.records if r.getMessage() == "retrieved"][-2:]
    assert latest["recency_sections"] == ["news"]
    assert isinstance(latest["recency"], int)  # milliseconds spent on the date scan
    assert ordinary["recency_sections"] is None and "recency" not in ordinary


async def test_upcoming_events_are_compared_with_today(world):
    result = await world["retriever"].retrieve("Which upcoming events will Acme attend?")
    coverage = result.recency.coverage[0]
    assert (coverage.total, coverage.upcoming) == (2, 1)
    events = [c.url for c in result.chunks if c.section == "event"]
    assert events == [ORIGIN + "/event/future-summit", ORIGIN + "/event/past-fair"]

    # After the summit, nothing is upcoming - and the note says so.
    world["retriever"].today = lambda: date(2026, 12, 10)
    later = await world["retriever"].retrieve("Which upcoming events will Acme attend?")
    assert later.recency.coverage[0].upcoming == 0
    context, _ = build_context(later.chunks, 10_000, later.recency, world["sections"])
    assert "none start on or after 2026-12-10" in context
    assert "Event start date: 2026-12-03 (past)" in context


async def test_unknown_dates_are_reported_not_invented(world):
    result = await world["retriever"].retrieve("What are the latest case studies?")
    cases = [c for c in result.chunks if c.section == "casestudy"]
    assert [c.url for c in cases][0] == ORIGIN + "/casestudy/dated"
    assert (result.recency.coverage[0].dated, result.recency.coverage[0].total) == (1, 2)
    context, used = build_context(result.chunks, 10_000, result.recency, world["sections"])
    assert "only 1 of 2 have a publication date" in context and "not the newest overall" in context
    migrated = next(c for c in used if c.url == ORIGIN + "/casestudy/migrated")
    assert "Publication date: unknown" in describe_item(migrated, world["sections"], result.recency)


async def test_ordinary_questions_are_unaffected(world, fake_models):
    retriever = world["retriever"]
    on = await retriever.retrieve("When was Acme Consulting founded?")
    off = await retriever.retrieve(
        "When was Acme Consulting founded?",
        settings=retriever.profile.retrieval.model_copy(update={"recency": False}),
    )
    assert on.recency is None
    assert [c.id for c in on.chunks] == [c.id for c in off.chunks]
    assert "2009" in on.chunks[0].text
    assert not any(RECENCY_QUERY in c.matched_queries for c in on.candidates + on.chunks)
    # The reranker saw no dates.
    rerank_prompts = [prompt for kind, prompt in fake_models.calls if kind == "RerankResult"]
    assert rerank_prompts and not any("date:" in p for p in rerank_prompts[-2:])


async def test_ordinary_questions_keep_their_excerpts(world, monkeypatch):
    import shopsage.rag.retriever as retriever_module

    async def must_not_run(*_args, **_kwargs):
        raise AssertionError("with_substance ran for an ordinary question")

    monkeypatch.setattr(retriever_module, "with_substance", must_not_run)
    result = await world["retriever"].retrieve("When was Acme Consulting founded?")
    assert result.recency is None and "2009" in result.chunks[0].text


async def test_an_index_without_section_payload_is_retrieved_as_before(world):
    # A section the stored chunks were never tagged with: nothing to order by.
    press = ContentSection(
        id="press", label="press releases", url_pattern="/press/", query_terms=["press"]
    )
    profile = world["retriever"].profile
    profile = profile.model_copy(
        update={"content": profile.content.model_copy(update={"sections": [press]})}
    )
    retriever = AdvancedRetriever(world["store"], profile, today=lambda: TODAY)
    result = await retriever.retrieve("What is the latest press coverage of Acme?")
    assert result.recency is None and result.chunks
    assert not any(RECENCY_QUERY in c.matched_queries for c in result.chunks)


async def test_recency_can_be_switched_off(world):
    retriever = world["retriever"]
    off = await retriever.retrieve(
        "What are the latest blog posts?",
        settings=retriever.profile.retrieval.model_copy(update={"recency": False}),
    )
    assert off.recency is None
    assert not any(RECENCY_QUERY in c.matched_queries for c in off.chunks)


async def test_upcoming_webinars_use_the_session_date(world):
    result = await world["retriever"].retrieve("Are there any upcoming webinars?")
    assert result.recency.intent.mode == "upcoming"
    coverage = result.recency.coverage[0]
    assert (coverage.total, coverage.sessions, coverage.upcoming, coverage.published) == (
        2,
        2,
        1,
        1,
    )
    webinars = [c.url for c in result.chunks if c.section == "webinar"]
    assert webinars == [ORIGIN + "/webinar/future-session", ORIGIN + "/webinar/old-session"]
    context, _ = build_context(result.chunks, 10_000, result.recency, world["sections"])
    assert "Webinar session date: 2026-12-03 (upcoming)" in context
    # The 2023 session is past, and its unknown publication date is not filled in.
    assert "Publication date: unknown\nWebinar session date: 2023-11-21 (past)" in context


async def test_latest_webinars_do_not_use_the_session_date(world):
    result = await world["retriever"].retrieve("What are the latest webinars?")
    assert result.recency.intent.mode == "latest"
    first = result.chunks[0]
    # Ordered by publication date: only the future-session webinar has one.
    assert first.url == ORIGIN + "/webinar/future-session" and first.published_date == "2026-10-20"
    coverage = result.recency.coverage[0]
    assert (coverage.dated, coverage.published, coverage.sessions) == (1, 1, 2)


async def test_a_dated_item_the_reranker_skips_is_scored_again(world, fake_models, monkeypatch):
    """Observed live: with ~30 candidates the reranker left one blog post out of its ranking."""
    from shopsage.rag.reranker import RerankResult

    real = fake_models.structured_reply
    skipped: list[int] = []

    def skip_newest_post(schema, prompt):
        reply = real(schema, prompt)
        if schema is RerankResult and not skipped:
            # Leave the newest post out of the first ranking only.
            ids = re.findall(r"# CHUNK ID: (\d+)\nFrom: Enterprise learning blog post", prompt)
            if ids:
                skipped.append(int(ids[0]))
                reply.ranking = [r for r in reply.ranking if r.chunk_id != int(ids[0])]
        return reply

    monkeypatch.setattr(fake_models, "structured_reply", skip_newest_post)
    result = await world["retriever"].retrieve("What are the latest blog posts?")
    assert skipped, "the fake reranker never skipped the post"
    assert result.chunks[0].url == ORIGIN + "/blog/new-post"
    assert result.chunks[0].rerank_score and result.chunks[0].rerank_score > 0


async def test_an_ordinary_question_keeps_forgotten_chunks_irrelevant(
    world, fake_models, monkeypatch
):
    from shopsage.rag.reranker import RerankResult

    real = fake_models.structured_reply
    calls: list[int] = []

    def skip_first(schema, prompt):
        reply = real(schema, prompt)
        if schema is RerankResult:
            calls.append(len(reply.ranking))
            reply.ranking = [r for r in reply.ranking if r.chunk_id != 1]
        return reply

    monkeypatch.setattr(fake_models, "structured_reply", skip_first)
    await world["retriever"].retrieve("When was Acme Consulting founded?")
    assert len(calls) == 1  # no follow-up scoring call outside recency questions
