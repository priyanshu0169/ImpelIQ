"""
Recency: "what are the latest case studies?", "which events are coming up?".

Similarity search has no notion of time, which made recency the weakest category in
the baseline (evaluation/BASELINE.md): a 2017 article whose "Related" block repeats a
new headline matches "latest news" better than the new article itself. This module
adds dates - but only for questions that explicitly ask for the newest or upcoming
items. Every other question is retrieved exactly as before.

    question ─► detect_recency() ── None ──► ordinary retrieval, untouched
                    │ RecencyIntent: which sections ("case studies"), latest/upcoming
                    ▼
    dated_candidates()  the newest dated documents of those sections (first chunk of
                        each), plus how many items in each section have a date at all;
                        with_substance() swaps a bare title for an informative chunk
                    ▼
    ... the normal rerank, with those candidates added; the reranker also sees dates ...
                    ▼
    order_by_date()     relevant dated items of the sections first, by date; everything
                        else after them in relevance order. Relevance gates, date orders.
                        One chunk per page; an uninformative one is swapped as above.
                    ▼
    describe_item()     every excerpt's labelled dates, and recency_note(): what each
    recency_note()      label means, today's date, how complete the dates are

Three dates, never interchangeable (see scraper/dates.py):

* publication date      - when the page was published; orders "latest" questions
* event start date      - when an event takes place
* webinar session date  - when a webinar session takes place

"Upcoming" questions compare an item's event/session date with today. "Latest"
questions order by publication date (events: by start date): a webinar whose session was
last week is not therefore a new webinar.

Undated items are never given a position by date: they keep their relevance order, and
when a section's dates are incomplete the note says so, so the answer cannot claim that
the newest *dated* case study is the newest one overall.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from shopsage.rag.models import RetrievedChunk
from shopsage.site_profile import ContentSection
from shopsage.vector_store import KnowledgeStore

# Marks candidates that came from the date scan rather than a search query.
RECENCY_QUERY = "(newest dated items)"
# A chunk shorter than this, with no line of body text, says nothing about its page (see
# uninformative): a page title over its breadcrumb trail, a lone "## Contact Us".
MIN_INTRODUCTION_CHARACTERS = 200
_HEADING_OR_LIST_ITEM = re.compile(r"^\s*(?:#{1,6}\s|[-*+](?:\s|$))")
# How many of a document's first chunks may stand in for an uninformative one.
OPENING_CHUNKS = 4

DateField = Literal["published", "event_start", "webinar_session"]
DATE_LABELS: dict[str, str] = {
    "published": "Publication date",
    "event_start": "Event start date",
    "webinar_session": "Webinar session date",
}
# How an excerpt outside the configured sections describes its kind of content.
_CONTENT_TYPE_LABELS = {
    "page": "web page",
    "navigation": "site menu",
    "policy": "policy page",
    "guide": "resource page",
    "blog": "blog or news page",
    "faq": "FAQ",
    "other": "web page",
}

# Words that explicitly ask for the newest items. "new" alone is not one of them: "new
# features" and "New York" are not recency questions.
_LATEST = re.compile(
    r"\b(latest|newest|newer|most recent|more recent|recent(ly)?|what'?s new|what is new|"
    r"anything new|new (posts?|articles?|blogs?|releases?|announcements?)\b)",
    re.IGNORECASE,
)
_UPCOMING = re.compile(r"\b(upcoming|coming up|forthcoming)\b", re.IGNORECASE)
# Forward-looking only when a section that takes place on a date (events, webinars) is
# named: "which events are you attending?" is about upcoming events; "who is attending?"
# alone is not a date question.
_SESSION_FUTURE = re.compile(
    r"\b(next|future|attending|will (\w+ ){0,2}(attend|exhibit|present|speak|be at|host))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RecencyIntent:
    mode: Literal["latest", "upcoming"]
    sections: tuple[ContentSection, ...]


@dataclass
class SectionCoverage:
    section: ContentSection
    total: int = 0  # documents of the section in the knowledge base
    dated: int = 0  # ... with a valid date of the kind that orders this question
    published: int = 0  # ... with a publication date
    sessions: int = 0  # ... with an event/session date (sections that have one)
    upcoming: int = 0  # ... whose event/session is today or later


@dataclass
class RecencyContext:
    """What retrieval learned about dates, for ordering and for the answering model."""

    intent: RecencyIntent
    today: date
    coverage: list[SectionCoverage] = field(default_factory=list)

    @property
    def section_ids(self) -> set[str]:
        return {section.id for section in self.intent.sections}


def today_in(timezone: str) -> date:
    """Today in the site's time zone ("upcoming" depends on where the site is)."""
    try:
        return datetime.now(ZoneInfo(timezone)).date()
    except (ZoneInfoNotFoundError, ValueError):
        return datetime.now(UTC).date()


def detect_recency(question: str, sections: Sequence[ContentSection]) -> RecencyIntent | None:
    """
    A RecencyIntent when the question explicitly asks for the newest or upcoming items
    of dated content; None otherwise (by far the common case).
    """
    if not sections:
        return None
    named = [section for section in sections if section.named_in(question)]
    named_sessions = [s for s in named if s.session_field]
    upcoming = bool(_UPCOMING.search(question)) or (
        bool(named_sessions) and bool(_SESSION_FUTURE.search(question))
    )
    if not upcoming and not _LATEST.search(question):
        return None

    if named:
        chosen = named
    elif upcoming:
        chosen = [s for s in sections if s.session_field]
    else:
        chosen = [s for s in sections if s.dates_reliable and s.date_field == "published"]
    if not chosen:
        return None
    return RecencyIntent(mode="upcoming" if upcoming else "latest", sections=tuple(chosen))


# --- Which date orders what --------------------------------------------------------------


def ordering_field(section: ContentSection, mode: str) -> DateField:
    """
    "Upcoming" questions: when the item takes place (if it does). Otherwise the section's
    own ordering date - for webinars the publication date, never the session date.
    """
    if mode == "upcoming" and section.session_field:
        return section.session_field
    return section.date_field


def field_date(chunk: RetrievedChunk, date_field: str) -> date | None:
    value = {
        "published": chunk.published_date,
        "event_start": chunk.event_start_date,
        "webinar_session": chunk.webinar_session_date,
    }.get(date_field)
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def chunk_date(chunk: RetrievedChunk, section: ContentSection, mode: str = "latest") -> date | None:
    """The date that orders this chunk within its section for this kind of question."""
    return field_date(chunk, ordering_field(section, mode))


def _date_key(chunk: RetrievedChunk, section: ContentSection, today: date, mode: str) -> tuple:
    """Items taking place today or later first (soonest first); then newest first."""
    date_field = ordering_field(section, mode)
    day = field_date(chunk, date_field)
    assert day is not None
    if date_field != "published" and day >= today:
        return (0, day.toordinal(), 0.0)
    # Same-day items: the later publication time first.
    stamp = chunk.published_at if date_field == "published" else None
    return (1, -day.toordinal(), -_seconds(stamp))


def _seconds(timestamp: str | None) -> float:
    try:
        return datetime.fromisoformat(timestamp).timestamp() if timestamp else 0.0
    except ValueError:
        return 0.0


# --- Candidates and order ----------------------------------------------------------------


async def dated_candidates(
    store: KnowledgeStore,
    site_id: str,
    intent: RecencyIntent,
    today: date,
    limit: int,
) -> tuple[list[RetrievedChunk], list[SectionCoverage]]:
    """
    The newest dated documents of the intent's sections (their first chunk, which holds
    the title and introduction), and each section's date coverage.

    `limit` is shared between the sections, so asking about two sections does not double
    the reranker's work.
    """
    sections = {section.id: section for section in intent.sections}
    found: dict[str, list[RetrievedChunk]] = {section_id: [] for section_id in sections}
    async for point in store.scroll_points(
        store.site_filter(site_id, section=list(sections), chunk_index=0), payload=True
    ):
        chunk = RetrievedChunk.from_payload(str(point.id), 0.0, point.payload or {}, RECENCY_QUERY)
        if chunk.section in found:
            found[chunk.section].append(chunk)

    per_section = max(3, limit // len(sections))
    picked = []
    coverage: list[SectionCoverage] = []
    for section_id, section in sections.items():
        items = found[section_id]
        dated = [chunk for chunk in items if chunk_date(chunk, section, intent.mode)]
        dated.sort(key=lambda chunk, s=section: _date_key(chunk, s, today, intent.mode))
        picked.extend(dated[:per_section])
        session = section.session_field
        coverage.append(
            SectionCoverage(
                section=section,
                total=len(items),
                dated=len(dated),
                published=sum(1 for c in items if field_date(c, "published")),
                sessions=sum(1 for c in items if session and field_date(c, session)),
                upcoming=sum(
                    1
                    for c in items
                    if session and (day := field_date(c, session)) is not None and day >= today
                ),
            )
        )
    return await with_substance(store, site_id, picked, else_second=True), coverage


def uninformative(text: str) -> bool:
    """
    A short chunk with no line of body text - only headings and list items: a page title
    over its breadcrumb trail ("- Home / - Blog / - <title>"), or a lone "## Contact Us".
    A short chunk that does have one ("May 17-20, 2026 / Los Angeles") is informative.
    """
    if len(text) >= MIN_INTRODUCTION_CHARACTERS:
        return False
    return not any(
        line.strip() and not _HEADING_OR_LIST_ITEM.match(line) for line in text.splitlines()
    )


async def with_substance(
    store: KnowledgeStore,
    site_id: str,
    chunks: list[RetrievedChunk],
    *,
    else_second: bool = False,
) -> list[RetrievedChunk]:
    """
    Let the first informative chunk among the same document's opening chunks stand in for
    an uninformative one. A bare title is scored as irrelevant by the reranker next to
    real paragraphs, and a lone "## Contact Us" does not even tell the answering model
    which event it is about.

    Only the excerpt changes: the item keeps its title, URL, section, dates and scores,
    and a chunk of another document is never used. When the opening chunks have nothing
    better, the chunk is kept - or, with `else_second` (the date scan's first chunks),
    replaced by the second chunk as before.
    """
    thin = {c.document_id for c in chunks if uninformative(c.text)}
    if not thin:
        return chunks
    opening: dict[str, list[tuple[int, RetrievedChunk]]] = {}
    async for point in store.scroll_points(
        store.site_filter(site_id, document_id=list(thin), chunk_index=list(range(OPENING_CHUNKS))),
        payload=True,
    ):
        payload = point.payload or {}
        chunk = RetrievedChunk.from_payload(str(point.id), 0.0, payload, RECENCY_QUERY)
        opening.setdefault(chunk.document_id, []).append((payload.get("chunk_index", 0), chunk))

    def stand_in(chunk: RetrievedChunk) -> RetrievedChunk:
        if not uninformative(chunk.text):
            return chunk
        ordered = sorted(opening.get(chunk.document_id, []), key=lambda pair: pair[0])
        others = [(index, c) for index, c in ordered if c.id != chunk.id]
        found = next((c for _, c in others if not uninformative(c.text)), None)
        if found is None and else_second:
            found = next((c for index, c in others if index == 1), None)
        if found is None:
            return chunk
        return as_excerpt_of(chunk, found)

    return [stand_in(chunk) for chunk in chunks]


def as_excerpt_of(chunk: RetrievedChunk, other: RetrievedChunk) -> RetrievedChunk:
    """
    `other` (a chunk of the same document) shown in `chunk`'s place: only the excerpt
    changes - the item keeps its title, URL, section, dates and scores.
    """
    return chunk.model_copy(
        update={
            "id": other.id,
            "text": other.text,
            "heading_path": other.heading_path,
            "headline": other.headline,
            "summary": other.summary,
        }
    )


def order_by_date(
    chunks: list[RetrievedChunk], recency: RecencyContext, min_rerank_score: float
) -> list[RetrievedChunk]:
    """
    Relevant, dated chunks of the asked-about sections first, ordered by date; all other
    chunks after them, in the relevance order they arrived in.

    "Relevant" means a rerank score of at least `min_rerank_score` - or no score at all,
    when reranking is switched off and every chunk came from a similarity search.
    """
    mode = recency.intent.mode
    sections = {section.id: section for section in recency.intent.sections}
    promoted: list[tuple[tuple, RetrievedChunk]] = []
    rest: list[RetrievedChunk] = []
    for chunk in chunks:
        section = sections.get(chunk.section or "")
        relevant = chunk.rerank_score is None or chunk.rerank_score >= min_rerank_score
        if section is not None and relevant and chunk_date(chunk, section, mode):
            promoted.append((_date_key(chunk, section, recency.today, mode), chunk))
        else:
            rest.append(chunk)
    # Stable: equal dates keep their relevance order.
    promoted.sort(key=lambda pair: pair[0])
    return [chunk for _, chunk in promoted] + rest


# --- What the models are shown ------------------------------------------------------------


def describe_item(
    chunk: RetrievedChunk,
    sections: Sequence[ContentSection] = (),
    recency: RecencyContext | None = None,
) -> list[str]:
    """
    The labelled lines shown above an excerpt (to the answering model, the reranker and
    the judge alike), so no date can be mistaken for another.

    For a recency question, every excerpt states its content type, its publication date
    ("unknown" when there is no reliable one) and, where the kind of content takes place
    on a date, that date marked past/upcoming against today. For any other question only
    dated content (news, blog posts, events ...) gets its known dates; pages outside the
    configured sections (services, about us ...) get no lines: their CMS dates mean nothing.
    """
    section = next((s for s in sections if s.id == chunk.section), None)
    if recency is None and section is None:
        return []
    lines: list[str] = []
    if recency is not None:
        kind = section.singular if section else _CONTENT_TYPE_LABELS.get(chunk.content_type)
        lines.append(f"Content type: {kind or chunk.content_type}")
    published = chunk.published_date if section is not None else None
    if published or recency is not None:
        lines.append(f"{DATE_LABELS['published']}: {published or 'unknown'}")
    for date_field in ("event_start", "webinar_session"):
        day = field_date(chunk, date_field)
        expected = section is not None and section.session_field == date_field
        if day is None:
            if recency is not None and expected:
                lines.append(f"{DATE_LABELS[date_field]}: unknown")
            continue
        when = ""
        if recency is not None:
            when = " (upcoming)" if day >= recency.today else " (past)"
        lines.append(f"{DATE_LABELS[date_field]}: {day.isoformat()}{when}")
    return lines


def recency_note(recency: RecencyContext, offerings: Sequence[str] = ()) -> str:
    """
    The date legend for a recency question, placed above the excerpts: what each date
    label means, the order the excerpts are in, and how complete the dates are. Only
    facts the knowledge base supports.

    "What is the latest news?" was answered with one item although the next ones were
    shown too: a "latest" question asks for the newest few. When the question names an
    offering ("the latest on lumi'k"), every listed item whose excerpt mentions it belongs
    in the answer - and none whose excerpt does not.
    """
    today = recency.today.isoformat()
    upcoming = recency.intent.mode == "upcoming"
    order = (
        "things that take place today or later first (soonest first), then past ones "
        "(most recent first)"
        if upcoming
        else "the newest dated items first"
    )
    lines = [
        f"About the dates below (today is {today}):",
        '- Publication date: when the item was published on the website. "unknown" means '
        "there is no reliable date: never guess one, and never present an undated item as "
        "new or recent.",
        "- Event start date / Webinar session date: when the event or session takes place, "
        "not when it was published. (past) and (upcoming) compare it with today: never call "
        "a past one upcoming, and never call a webinar new or recent because of its session "
        "date.",
        f"- The excerpts are in the order to present them: for the kinds of content asked "
        f"about, {order}; then other relevant excerpts. If you list only some items, take "
        "them from the top; do not skip one to include a later one.",
    ]
    if not upcoming:
        lines.append(
            "- Asked for the latest items: present the newest few relevant ones, up to five, "
            "newest first - not only the single newest."
        )
    if offerings:
        names = " or ".join(offerings)
        lines.append(
            f"- Asked about {names}: include every listed item whose excerpt mentions "
            f"{names}, newest first, even if that is more than five. Do not present an item "
            f"as related to {names} unless its excerpt says so."
        )
    for item in recency.coverage:
        if item.total == 0:
            continue
        lines.append(_coverage_line(item, recency.intent.mode, today))
    return "\n".join(lines)


def _coverage_line(item: SectionCoverage, mode: str, today: str) -> str:
    section, label = item.section, item.section.label
    date_field = ordering_field(section, mode)
    if date_field != "published":
        what = "start" if date_field == "event_start" else "have a session"
        known = f"{item.sessions} of {item.total} have a known date"
        if item.upcoming:
            return f"- {label}: {known}; {item.upcoming} {what} on or after {today}."
        return (
            f"- {label}: {known}; none {what} on or after {today}. Say that no upcoming "
            f"{label} are listed, and present the ones shown as past {label}."
        )
    sessions = f" {item.sessions} of {item.total} show a session date." if item.sessions else ""
    undated = item.total - item.published
    if undated == 0:
        return f"- {label}: all {item.total} have a publication date.{sessions}"
    if not section.dates_reliable or undated * 2 >= item.total:
        return (
            f"- {label}: only {item.published} of {item.total} have a publication date, so the "
            f"date order covers those {item.published} only; the other {undated} could be "
            f"newer or older. In the answer, say that only some {label} have a known "
            f"publication date, and call the dated ones the most recent dated {label}, not "
            f"the newest overall. Relevant undated ones may still be mentioned, with their "
            f"publication date as unknown.{sessions}"
        )
    return (
        f"- {label}: {item.published} of {item.total} have a publication date; "
        f"{undated} do not.{sessions}"
    )
