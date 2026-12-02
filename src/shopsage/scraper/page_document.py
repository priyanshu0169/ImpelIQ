"""
Convert a parsed page into a canonical Document - or decide it should not be one.

Returning None is a routine outcome, not an error: `noindex` pages, and pages with
too little text to carry an answer (redirect stubs, error pages, JavaScript shells).

The subtle part is the page's declared `<link rel="canonical">`. It is honoured
**only when it simplifies the fetched path** (same host; its path segments are the
fetched path with decoration stripped from one end). That still collapses `?page=1`,
session-decorated, paginated and category-scoped variants of one article.

Anything else is recorded in metadata and otherwise ignored, because real sites get
the tag wrong in a way that silently destroys content: acme-learning.example served
`/about-us/leadership/jane-doe/` declaring `/about-us/leadership/john-smith/`
as its canonical. Honouring it stored one leader's biography under the other's URL,
and the assistant answered questions about one person with another's career.
Nothing legitimate is lost by distrusting it: byte-identical pages still collapse,
because the crawler de-duplicates on content hash.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from shopsage.documents import Document, create_document
from shopsage.scraper.dates import decide_published_date, parse_session_start
from shopsage.scraper.html_document import ParsedPage
from shopsage.scraper.urls import classify_url, normalize_url
from shopsage.site_profile import ClassifyRule, DateRange

# Below this a page is a stub, an error page, or a shell whose content arrives by
# JavaScript we did not run.
MIN_TEXT_LENGTH = 120

CanonicalReason = Literal["absent", "unparseable", "foreign-host", "unrelated-path", "accepted"]


@dataclass(frozen=True)
class CanonicalVerdict:
    identity: str | None  # the canonical to adopt as identity, when trustworthy
    declared: str | None  # what the page declared (normalised), trusted or not
    reason: CanonicalReason


def page_to_document(
    page: ParsedPage,
    *,
    url: str,
    site_id: str,
    source_id: str,
    default_content_type: str = "page",
    classify: Sequence[ClassifyRule] = (),
    max_document_characters: int = 200_000,
    last_modified: str | None = None,
    depth: int | None = None,
    untrusted_dates: Sequence[DateRange] = (),
) -> Document | None:
    """Build the Document for one fetched page (`url` = the URL after redirects)."""
    if page.noindex:
        return None

    text = truncate(page.text, max_document_characters)
    if len(text.strip()) < MIN_TEXT_LENGTH:
        return None

    canonical = classify_canonical(page.canonical_url, url)
    # The reference is the document's identity and where a customer is sent: the URL
    # actually fetched, unless the page's canonical merely simplified it.
    location = canonical.identity or url

    metadata: dict[str, str | int | bool] = {}
    if page.description:
        metadata["description"] = page.description
    if last_modified:
        metadata["last_modified"] = last_modified
    if depth is not None:
        metadata["depth"] = depth
    # Only when it differs, so the interesting case (a redirect or accepted
    # canonical) stands out.
    if location != url:
        metadata["fetched_url"] = url
    # A canonical that was declared but refused is a defect in someone's site. Kept on
    # the document (not only in a log line) so whoever investigates a suspect answer
    # can see the page misdeclared its own identity.
    if canonical.declared is not None and canonical.identity is None:
        metadata["canonical_mismatch"] = True
        metadata["declared_canonical_url"] = canonical.declared
    # Publication, event and webinar session dates are separate fields: an event page is
    # often published weeks before (or, after a migration, long after) the event itself.
    metadata.update(decide_published_date(page.published_dates, untrusted_dates).metadata())
    for shown, kind in ((page.event_date_text, "event"), (page.webinar_date_text, "webinar")):
        if (session := parse_session_start(shown, kind)) is not None:
            metadata.update(session.metadata())

    return create_document(
        site_id=site_id,
        source_id=source_id,
        source_type="website",
        content_type=classify_url(location, classify, default_content_type),
        reference=location,
        url=location,
        title=page.title,
        text=text,
        locale=page.locale,
        metadata=metadata,
    )


def classify_canonical(canonical_url: str | None, fetched_url: str) -> CanonicalVerdict:
    """
    Decide whether a page's declared canonical may serve as the document's identity.

    Three rejections, each an observed failure rather than a hypothetical one:

    * `unparseable` - not a usable http(s) URL at all.
    * `foreign-host` - another domain; also catches the templating bug that doubles the
      origin (`https://example.comhttps://example.com/page` parses with host
      `example.comhttps`), so "did it parse" was never a sufficient check.
    * `unrelated-path` - same host, a different (sibling or deeper) page. The dangerous
      one, precisely because it looks well-formed.
    """
    if canonical_url is None:
        return CanonicalVerdict(None, None, "absent")

    normalized = normalize_url(canonical_url, fetched_url)
    if normalized is None:
        return CanonicalVerdict(None, None, "unparseable")

    declared, fetched = urlsplit(normalized), urlsplit(fetched_url)
    if declared.hostname != fetched.hostname:
        return CanonicalVerdict(None, normalized, "foreign-host")
    if _simplifies_path(declared.path, fetched.path):
        return CanonicalVerdict(normalized, normalized, "accepted")
    return CanonicalVerdict(None, normalized, "unrelated-path")


def _simplifies_path(declared_path: str, fetched_path: str) -> bool:
    """
    Whether the canonical *simplifies* the fetched path rather than replacing it.

    Legitimate uses point from a decorated URL to a plainer one naming the same content:
    `/category/shoes/help/returns` -> `/help/returns`, `/help/returns/page/2` ->
    `/help/returns`. The canonical's segments are then a prefix or a suffix of the
    fetched path's, and never longer. Equal paths satisfy both (the query-only case).

    A canonical of `/` is refused for any deeper page, although it is technically a
    prefix of everything: a template emitting the site root as every page's canonical
    is a common bug, and honouring it would collapse a whole site into its homepage.
    """
    wanted = _segments(declared_path)
    actual = _segments(fetched_path)

    if not wanted:
        return not actual
    if len(wanted) > len(actual):
        return False
    return actual[: len(wanted)] == wanted or actual[len(actual) - len(wanted) :] == wanted


def _segments(path: str) -> list[str]:
    return [segment for segment in path.split("/") if segment]


def truncate(text: str, limit: int) -> str:
    """
    Cut at a paragraph boundary where possible.

    The ceiling stops one enormous page dominating a crawl's memory and producing
    hundreds of chunks of boilerplate. Cutting at a blank line leaves something
    coherent; cutting mid-sentence would leave a fragment that reads as an error.
    """
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    last_break = clipped.rfind("\n\n")
    return clipped[:last_break] if last_break > limit / 2 else clipped
