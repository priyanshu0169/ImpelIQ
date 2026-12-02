"""Publication and event dates read from a page's own HTML (no network, no models)."""

from __future__ import annotations

import json
from datetime import date

import pytest

from shopsage.scraper.dates import (
    JSON_LD,
    OPEN_GRAPH,
    decide_published_date,
    parse_declared_date,
    parse_event_start,
    parse_session_start,
)
from shopsage.scraper.html_document import parse_html_page
from shopsage.scraper.page_document import page_to_document
from shopsage.site_profile import DateRange

PROSE = "This paragraph is long enough to be a real page and not a stub. " * 4
MIGRATION = DateRange.model_validate(
    {"from": "2025-10-27", "to": "2025-11-02", "reason": "migration"}
)


def html(head: str = "", body: str = "") -> str:
    return (
        f"<html lang='en'><head><title>Post</title>{head}</head>"
        f"<body><main><h1>Post</h1><p>{PROSE}</p>{body}</main></body></html>"
    )


def og(value: str) -> str:
    return f'<meta property="article:published_time" content="{value}">'


def json_ld(*nodes: dict, graph: bool = True) -> str:
    data = {"@context": "https://schema.org", "@graph": list(nodes)} if graph else nodes[0]
    return f'<script type="application/ld+json">{json.dumps(data)}</script>'


def metadata_of(
    page_html: str,
    *,
    selector: str | None = None,
    webinar_selector: str | None = None,
    untrusted=(MIGRATION,),
) -> dict:
    page = parse_html_page(
        page_html, event_date_selector=selector, webinar_date_selector=webinar_selector
    )
    document = page_to_document(
        page,
        url="https://example.com/news/post",
        site_id="s",
        source_id="web",
        untrusted_dates=untrusted,
    )
    assert document is not None
    return document.metadata


# --- Sources, in priority order -----------------------------------------------------------


def test_open_graph_published_time_is_used_first():
    meta = metadata_of(
        html(
            og("2026-10-08T12:33:39+00:00")
            + json_ld({"@type": "WebPage", "datePublished": "2020-01-01T00:00:00+00:00"})
        )
    )
    assert meta["published_date"] == "2026-10-08"
    assert meta["published_at"] == "2026-10-08T12:33:39+00:00"
    assert meta["published_date_source"] == OPEN_GRAPH
    assert meta["published_date_status"] == "ok"


def test_json_ld_is_the_fallback_when_open_graph_is_absent():
    meta = metadata_of(
        html(json_ld({"@type": "WebPage", "datePublished": "2026-01-27T08:20:24+00:00"}))
    )
    assert (meta["published_date"], meta["published_date_source"]) == ("2026-01-27", JSON_LD)


def test_json_ld_prefers_the_article_node_and_reads_plain_objects_and_lists():
    page = html(
        json_ld(
            {"@type": "WebPage", "datePublished": "2025-10-30T00:00:00+00:00"},
            {"@type": ["Article", "BlogPosting"], "datePublished": "2026-09-10T09:00:00+00:00"},
        )
    )
    assert metadata_of(page)["published_date"] == "2026-09-10"
    plain = html(json_ld({"@type": "NewsArticle", "datePublished": "2026-03-18"}, graph=False))
    assert metadata_of(plain)["published_date"] == "2026-03-18"


def test_modified_dates_are_never_publication_dates():
    page = html(
        '<meta property="article:modified_time" content="2026-10-28T05:33:47+00:00">'
        + json_ld({"@type": "WebPage", "dateModified": "2026-10-28T05:33:47+00:00"})
    )
    meta = metadata_of(page)
    assert meta == {"published_date_status": "missing"}


# --- Missing, malformed and untrusted --------------------------------------------------------


def test_missing_date_is_recorded_as_missing():
    assert metadata_of(html()) == {"published_date_status": "missing"}


def test_malformed_open_graph_falls_back_to_json_ld():
    page = html(og("08/10/2026") + json_ld({"@type": "WebPage", "datePublished": "2026-10-08"}))
    meta = metadata_of(page)
    assert (meta["published_date"], meta["published_date_source"]) == ("2026-10-08", JSON_LD)


def test_only_malformed_dates_keep_the_raw_value_and_the_reason():
    page = html(og("not a date") + '<script type="application/ld+json">{broken json</script>')
    meta = metadata_of(page)
    assert meta["published_date_status"] == "malformed"
    assert meta["published_date_rejected"] == "not a date"
    assert meta["published_date_source"] == OPEN_GRAPH
    assert "published_date" not in meta
    assert (
        metadata_of(html(og("2026-02-30T10:00:00+00:00")))["published_date_status"] == "malformed"
    )


@pytest.mark.parametrize(
    ("value", "trusted"),
    [
        ("2025-10-26T23:59:59+00:00", True),  # the day before the window
        ("2025-10-27T00:00:00+00:00", False),  # first day: inclusive
        ("2025-10-30T11:02:00+00:00", False),
        ("2025-11-02T23:59:59+00:00", False),  # last day: inclusive
        ("2025-11-03T00:00:00+00:00", True),
    ],
)
def test_dates_inside_the_migration_window_are_unknown(value, trusted):
    meta = metadata_of(html(json_ld({"@type": "WebPage", "datePublished": value})))
    if trusted:
        assert meta["published_date_status"] == "ok" and meta["published_date"] == value[:10]
    else:
        assert meta["published_date_status"] == "untrusted"
        assert "published_date" not in meta
        assert meta["published_date_rejected"] == value
        assert meta["published_date_note"] == "migration"


def test_an_untrusted_date_is_not_replaced_by_a_lower_priority_source():
    # Both are the CMS post date: the JSON-LD copy is not more trustworthy than the OG one.
    candidates = [(OPEN_GRAPH, "2025-10-30T00:00:00+00:00"), (JSON_LD, "2024-01-01")]
    assert decide_published_date(candidates, [MIGRATION]).status == "untrusted"
    assert decide_published_date(candidates).day == date(2025, 10, 30)  # no window configured


# --- Time zones ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "day"),
    [
        ("2026-10-08T12:33:39+00:00", date(2026, 10, 8)),
        ("2026-10-08T12:33:39Z", date(2026, 10, 8)),
        # Early morning in India is the previous day in UTC: the page's own date is kept.
        ("2026-10-08T01:00:00+05:30", date(2026, 10, 8)),
        # Late evening in New York is the next day in UTC: still the page's own date.
        ("2026-10-08T22:00:00-05:00", date(2026, 10, 8)),
        ("2026-10-08T22:00:00", date(2026, 10, 8)),  # no offset at all
        ("2026-10-08", date(2026, 10, 8)),
    ],
)
def test_the_declared_calendar_date_is_kept_in_its_own_time_zone(value, day):
    parsed = parse_declared_date(value)
    assert parsed is not None and parsed[0] == day


def test_the_timestamp_keeps_its_offset():
    assert parse_declared_date("2026-10-08T01:00:00+05:30")[1] == "2026-10-08T01:00:00+05:30"
    assert parse_declared_date("2026-10-08T12:00:00Z")[1] == "2026-10-08T12:00:00+00:00"


# --- Events ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "start"),
    [
        ("May 17–20, 2026", date(2026, 5, 17)),
        ("April 21, 2026", date(2026, 4, 21)),
        ("October 7, 2026 – October 11, 2026", date(2026, 10, 7)),
        ("May 30 – June 2, 2026", date(2026, 5, 30)),
        ("Sept. 3rd 2026", date(2026, 9, 3)),
        ("December 31, 2026 – January 2, 2027", date(2026, 12, 31)),
    ],
)
def test_event_start_dates(text, start):
    event = parse_event_start(text)
    assert event is not None and event.status == "ok" and event.day == start


@pytest.mark.parametrize("text", ["Date to be announced", "May 2026", "February 30, 2026"])
def test_unreadable_event_dates_are_malformed(text):
    event = parse_event_start(text)
    assert event is not None and event.status == "malformed" and event.day is None


def test_event_start_and_publication_date_are_separate_fields():
    page = html(
        json_ld({"@type": "WebPage", "datePublished": "2026-09-02T07:00:00+00:00"}),
        body="<div class='meet-content'><div>October 7–11, 2026</div></div>",
    )
    meta = metadata_of(page, selector=".meet-content")
    assert meta["published_date"] == "2026-09-02"
    assert meta["event_start_date"] == "2026-10-07"
    assert meta["event_date_status"] == "ok"


def test_event_dates_need_the_configured_element():
    page = html(body="<p>Join us on May 17–20, 2026 in Los Angeles.</p>")
    # Body text is never mined for dates: without the site's date element there is none.
    assert "event_start_date" not in metadata_of(page, selector=".meet-content")
    assert "event_start_date" not in metadata_of(page, selector=None)
    broken = html(body="<div class='meet-content'>Dates to be confirmed</div>")
    meta = metadata_of(broken, selector=".meet-content")
    assert meta["event_date_status"] == "malformed"
    assert meta["event_date_text"] == "Dates to be confirmed"


# --- Webinar sessions ------------------------------------------------------------------------

WEBINAR_BOX = ".webinar-detail-box .w-100"


def webinar_page(session: str | None, published: str | None = None) -> str:
    box = (
        "<div class='webinar-detail-box'><div class='d-flex'>"
        f"<div class='w-100'>{session}</div></div>"
        "<div class='d-flex'><div class='w-100'>11:30 am EDT | 5:30 pm CET</div></div></div>"
        if session is not None
        else "<div class='webinar-detail-box'></div>"
    )
    head = json_ld({"@type": "WebPage", "datePublished": published}) if published else ""
    return html(head, body=box)


def test_webinar_session_date_is_read_from_its_element():
    meta = metadata_of(
        webinar_page("Wednesday, October 14, 2026", "2026-09-18T07:00:00+00:00"),
        webinar_selector=WEBINAR_BOX,
    )
    assert meta["webinar_session_date"] == "2026-10-14"
    assert meta["webinar_date_status"] == "ok"
    # Separate from the publication date - neither replaces the other.
    assert meta["published_date"] == "2026-09-18"
    assert "event_start_date" not in meta


def test_a_session_date_does_not_stand_in_for_an_unknown_publication_date():
    # Migration-stamped publication date: unknown. The session date stays a session date.
    meta = metadata_of(
        webinar_page("Tuesday, November 21, 2023", "2025-10-30T08:00:00+00:00"),
        webinar_selector=WEBINAR_BOX,
    )
    assert meta["webinar_session_date"] == "2023-11-21"
    assert meta["published_date_status"] == "untrusted" and "published_date" not in meta


def test_a_webinar_without_a_session_date_has_none():
    # Older webinar pages have an empty detail box: nothing is guessed from the body text.
    page = webinar_page(None).replace("</main>", "<p>Recorded on June 15, 2023.</p></main>")
    meta = metadata_of(page, webinar_selector=WEBINAR_BOX)
    assert not any(key.startswith("webinar_") for key in meta)
    assert not any(
        key.startswith("webinar_")
        for key in metadata_of(webinar_page("Thursday, June 15, 2023"), webinar_selector=None)
    )


@pytest.mark.parametrize(
    "shown",
    [
        "Date to be announced",  # no date at all
        "October 2026",  # no day
        "Thursday, February 30, 2026",  # no such day
        "Monday, October 14, 2026",  # October 14, 2026 is a Wednesday: which is wrong?
    ],
)
def test_unreadable_webinar_session_dates_are_malformed(shown):
    meta = metadata_of(webinar_page(shown), webinar_selector=WEBINAR_BOX)
    assert meta["webinar_date_status"] == "malformed"
    assert meta["webinar_date_text"] == shown
    assert "webinar_session_date" not in meta


@pytest.mark.parametrize(
    ("shown", "day"),
    [
        ("Wednesday, October 14, 2026", date(2026, 10, 14)),
        ("Thu, February 5, 2026", date(2026, 2, 5)),
        ("November 12, 2025", date(2025, 11, 12)),  # no weekday: nothing to contradict
    ],
)
def test_webinar_session_dates(shown, day):
    session = parse_session_start(shown, "webinar")
    assert session is not None and session.status == "ok" and session.day == day
    assert session.metadata() == {
        "webinar_session_date": day.isoformat(),
        "webinar_date_status": "ok",
    }
