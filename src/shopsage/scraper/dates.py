"""
Dates a page declares about itself: when it was published, and - for an event or a
webinar page - when the event starts or the webinar session takes place. These are three
separate facts with three separate metadata keys (`published_date`, `event_start_date`,
`webinar_session_date`); one is never used in place of another.

Publication date, most trustworthy first:

  1. `<meta property="article:published_time">`  (Open Graph, written by the CMS)
  2. JSON-LD `datePublished`  (schema.org; Article-like nodes before WebPage nodes)

Deliberately NOT used, because each one produces confident wrong dates:

* `dateModified` / `article:modified_time` - a typo fix would make a 2016 post "new";
* the crawl time - every page would be "published today";
* dates in the URL slug or the body text - a press release mentions other dates, and a
  blog post's "Related" block lists *other* posts' dates.

Time zones: the calendar date is taken exactly as the page wrote it, in the timestamp's
own offset. Converting "2026-10-08T01:00:00+05:30" to UTC would turn it into October 7 -
a one-day shift that makes the assistant contradict the page it cites.

A date that is present but cannot be trusted (unparseable, or inside one of the site's
`untrustedDateRanges` such as a CMS migration week) is recorded as unknown, together
with the reason and the raw value, so nobody mistakes "no date" for "never looked".
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

from bs4 import BeautifulSoup

from shopsage.site_profile import DateRange

OPEN_GRAPH = "article:published_time"
JSON_LD = "json-ld:datePublished"

DateStatus = Literal["ok", "missing", "malformed", "untrusted"]

# schema.org types whose datePublished is the publication date of the content itself.
_ARTICLE_TYPES = {
    "article", "blogposting", "newsarticle", "report", "scholarlyarticle", "techarticle",
    "socialmediaposting", "liveblogposting",
}  # fmt: skip
_PAGE_TYPES = {"webpage", "itempage", "collectionpage", "aboutpage", "faqpage", "contactpage"}

_MONTHS = {
    name: number
    for number, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],  # fmt: skip
        start=1,
    )
    for name in names
}
# "May 17", "May 17–20, 2026", "October 7, 2026 – October 11, 2026", "Sept. 3rd 2026"
_EVENT_START = re.compile(
    r"\b("
    + "|".join(sorted(_MONTHS, key=len, reverse=True))
    + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]  # date.weekday() order
_WEEKDAY = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|"
    r"thurs|fri|sat|sun)\b\.?,?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PublishedDate:
    status: DateStatus
    day: date | None = None
    timestamp: str | None = None  # the value as the page declared it (normalised ISO 8601)
    source: str | None = None  # OPEN_GRAPH or JSON_LD
    rejected: str | None = None  # the raw value, when present but not trusted
    note: str | None = None  # why it was not trusted

    def metadata(self) -> dict[str, str]:
        """Scalar document metadata (see documents.MetadataValue)."""
        fields = {
            "published_date_status": self.status,
            "published_date": self.day.isoformat() if self.day else None,
            "published_at": self.timestamp,
            "published_date_source": self.source,
            "published_date_rejected": self.rejected,
            "published_date_note": self.note,
        }
        return {key: value for key, value in fields.items() if value is not None}


@dataclass(frozen=True)
class SessionDate:
    """
    When something takes place - an event's start, a webinar's session - as opposed to
    when the page was published. The two are stored under separate keys, never merged:
    a webinar published in October about a session in July is not "from July".
    """

    status: Literal["ok", "malformed"]
    kind: Literal["event", "webinar"] = "event"
    day: date | None = None
    text: str | None = None  # what the page showed

    def metadata(self) -> dict[str, str]:
        field = "event_start_date" if self.kind == "event" else "webinar_session_date"
        if self.status == "ok" and self.day:
            return {field: self.day.isoformat(), f"{self.kind}_date_status": "ok"}
        return {
            f"{self.kind}_date_status": self.status,
            f"{self.kind}_date_text": (self.text or "")[:200],
        }


# --- Reading candidates from the HTML ----------------------------------------------------


def published_date_candidates(soup: BeautifulSoup) -> list[tuple[str, str]]:
    """
    Every declared publication date as (source, raw value), most trustworthy first.

    Must run before the page chrome is stripped: JSON-LD lives in <script> tags.
    """
    candidates: list[tuple[str, str]] = []
    meta = soup.select_one(f'meta[property="{OPEN_GRAPH}"]')
    raw = meta.get("content") if meta is not None else None
    if isinstance(raw, str) and raw.strip():
        candidates.append((OPEN_GRAPH, raw.strip()))

    ranked: list[tuple[int, str]] = []
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.string or script.get_text() or "")
        except (json.JSONDecodeError, TypeError):
            continue  # a broken JSON-LD block is common, and never fatal
        for node in _json_ld_nodes(data):
            value = node.get("datePublished")
            if isinstance(value, str) and value.strip():
                ranked.append((_type_rank(node.get("@type")), value.strip()))
    # Stable sort: within a rank, document order.
    candidates.extend((JSON_LD, value) for _, value in sorted(ranked, key=lambda item: item[0]))
    return candidates


def date_element_text(soup: BeautifulSoup, selector: str | None) -> str | None:
    """
    The text of the element a site uses for an event's or webinar session's date - the
    site profile names it. Body text is never searched for dates: a page mentions many.
    """
    if not selector:
        return None
    element = soup.select_one(selector)
    if element is None:
        return None
    text = re.sub(r"\s+", " ", element.get_text(" ")).strip()
    return text or None


def _json_ld_nodes(data: Any) -> Iterable[dict]:
    """Every object in a JSON-LD document: top level, lists and `@graph` (one level deep)."""
    stack = [data]
    while stack:
        item = stack.pop(0)
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            yield item
            if isinstance(item.get("@graph"), list):
                stack.extend(item["@graph"])


def _type_rank(node_type: Any) -> int:
    types = {str(t).lower() for t in (node_type if isinstance(node_type, list) else [node_type])}
    if types & _ARTICLE_TYPES:
        return 0
    if types & _PAGE_TYPES:
        return 1
    return 2


# --- Deciding ----------------------------------------------------------------------------


def parse_declared_date(value: str) -> tuple[date, str] | None:
    """
    (calendar date as declared, normalised timestamp) - or None when unparseable.

    The date is read in the value's own offset; it is never converted to UTC or to the
    server's time zone (see the module docstring).
    """
    text = value.strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            day = date.fromisoformat(text)
            return day, day.isoformat()
        moment = datetime.fromisoformat(text.replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError:
        return None
    return moment.date(), moment.isoformat()


def decide_published_date(
    candidates: Sequence[tuple[str, str]], untrusted: Sequence[DateRange] = ()
) -> PublishedDate:
    """
    The first well-formed candidate decides. Malformed values are skipped (the next source
    may still be good); a well-formed date inside an untrusted range makes the date
    unknown - it is NOT replaced by a lower-priority source, which on a CMS is the same
    re-stamped post date under another name.
    """
    malformed: tuple[str, str] | None = None
    for source, raw in candidates:
        parsed = parse_declared_date(raw)
        if parsed is None:
            malformed = malformed or (source, raw)
            continue
        day, timestamp = parsed
        for window in untrusted:
            if window.contains(day):
                return PublishedDate(
                    status="untrusted", source=source, rejected=raw[:100], note=window.reason
                )
        return PublishedDate(status="ok", day=day, timestamp=timestamp, source=source)
    if malformed is not None:
        return PublishedDate(status="malformed", source=malformed[0], rejected=malformed[1][:100])
    return PublishedDate(status="missing")


def parse_session_start(
    text: str | None, kind: Literal["event", "webinar"] = "event"
) -> SessionDate | None:
    """
    The start date in an event's or webinar session's date text:
    "May 17–20, 2026" -> 2026-05-17, "Wednesday, October 14, 2026" -> 2026-10-14.

    The year is the first one written after the start: "October 7, 2026 – October 11,
    2026" and "May 30 – June 2, 2026" both work. A weekday that contradicts the date
    ("Monday, October 14, 2026" - a Wednesday) makes the date malformed: one of the two
    is wrong and nothing says which. Returns None when there is no text.
    """
    if not text:
        return None
    start = _EVENT_START.search(text)
    year = _YEAR.search(text, start.end()) if start else None
    if start is None or year is None:
        return SessionDate(status="malformed", kind=kind, text=text)
    try:
        day = date(int(year.group(0)), _MONTHS[start.group(1).lower()], int(start.group(2)))
    except ValueError:  # "February 30"
        return SessionDate(status="malformed", kind=kind, text=text)
    weekday = _WEEKDAY.search(text[: start.start()])
    if weekday and _WEEKDAYS.index(weekday.group(1).lower()[:3]) != day.weekday():
        return SessionDate(status="malformed", kind=kind, text=text)
    return SessionDate(status="ok", kind=kind, day=day, text=text)


def parse_event_start(text: str | None) -> SessionDate | None:
    """An event's start date (see parse_session_start)."""
    return parse_session_start(text, "event")
