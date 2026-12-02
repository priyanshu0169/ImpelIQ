"""
Turn an HTML page into the fields a Document needs: title, heading-preserving text,
metadata (description, canonical, language, noindex, declared dates), links and the
site navigation.

A real HTML parser (BeautifulSoup on lxml) rather than regular expressions, on
purpose. Regex extraction ships navigation and footer copy into every chunk, which
degrades retrieval with no error and no obvious cause - the worst failure mode a
search system has. A crawler's input is real-world, often malformed markup, which is
exactly what a battle-tested parser with error recovery is for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from bs4.element import PreformattedString

from shopsage.scraper.dates import date_element_text, published_date_candidates
from shopsage.scraper.navigation import NavigationLink, extract_navigation

# Elements that appear on every page and belong to none of them.
#
# Removing these is the single highest-impact thing this file does. A menu repeated
# across 300 pages makes 300 chunks that are 40% identical; an embedding model cannot
# tell them apart, so retrieval returns whichever page happens to sort first.
CHROME_SELECTORS = (
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "iframe",
    "form",
    "nav",
    "header",
    "footer",
    "aside",
    '[aria-hidden="true"]',
    '[role="navigation"]',
    '[role="banner"]',
    '[role="contentinfo"]',
    '[role="search"]',
)

# Where a page's real content usually is, most reliable first. A site that marks up
# <main> is telling us something more reliable than any heuristic we could invent.
CONTENT_SELECTORS = ("main", '[role="main"]', "article", "#content", ".content", "body")

# Headings become Markdown ATX lines ("## Title") so the chunker can split on them.
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

# Elements that end a line of prose.
_BLOCK_ELEMENTS = {
    "p", "div", "section", "li", "tr", "td", "th", "dt", "dd", "blockquote", "pre",
    "figcaption", "br", "hr", "table", "ul", "ol", "dl",
}  # fmt: skip


@dataclass
class ParsedPage:
    title: str
    text: str  # Markdown-ish: headings as "## ", list items as "- "
    canonical_url: str | None = None
    locale: str | None = None
    noindex: bool = False
    description: str | None = None
    links: list[str] = field(default_factory=list)  # raw hrefs, unresolved
    # The page's own menu structure, read before the chrome is stripped.
    navigation: list[NavigationLink] = field(default_factory=list)
    # Declared publication dates as (source, raw value), most trustworthy first (dates.py).
    published_dates: list[tuple[str, str]] = field(default_factory=list)
    event_date_text: str | None = None  # what an event page shows as its dates
    webinar_date_text: str | None = None  # what a webinar page shows as its session date


def parse_html_page(
    html: str,
    *,
    event_date_selector: str | None = None,
    webinar_date_selector: str | None = None,
) -> ParsedPage:
    soup = BeautifulSoup(html, "lxml")

    # Metadata first: some of it lives in <head>, and links live in the chrome we
    # are about to delete.
    canonical_url = _attribute_of(soup, 'link[rel="canonical"]', "href")
    description = _attribute_of(soup, 'meta[name="description"]', "content")
    html_element = soup.find("html")
    lang = html_element.get("lang") if isinstance(html_element, Tag) else None
    noindex = _has_noindex(soup)
    title = _read_title(soup)  # before the strip: some sites put the <h1> in the header
    links = [str(anchor.get("href") or "") for anchor in soup.select("a[href]")]
    # Before the strip too: JSON-LD is a <script>, and the date element may sit in an <aside>.
    published_dates = published_date_candidates(soup)
    event_dates = date_element_text(soup, event_date_selector)
    webinar_dates = date_element_text(soup, webinar_date_selector)

    # Navigation MUST be read before the strip below, which removes `nav`, `header`
    # and `footer` outright. The menu is the only place a site publishes its complete
    # offering, and one line later it no longer exists in this tree.
    navigation = extract_navigation(soup)

    for selector in CHROME_SELECTORS:
        for element in soup.select(selector):
            # `extract` (detach) rather than `decompose` (destroy): an element nested in
            # one already removed would otherwise be destroyed twice.
            element.extract()

    return ParsedPage(
        title=title,
        text=_extract_text(soup),
        canonical_url=(canonical_url or "").strip() or None,
        locale=(str(lang).strip() if lang else "") or None,
        noindex=noindex,
        description=(description or "").strip() or None,
        links=[href for href in links if href],
        navigation=navigation,
        published_dates=published_dates,
        event_date_text=event_dates,
        webinar_date_text=webinar_dates,
    )


def _read_title(soup: BeautifulSoup) -> str:
    """
    Prefer the visible <h1> over <title>.

    A <title> is written for search engines and usually carries a suffix -
    "Returns Policy | Example Store" - that would appear in every citation.
    The <h1> is what the page calls itself.
    """
    h1 = soup.find("h1")
    title = soup.find("title")
    candidates = [
        h1.get_text() if h1 else None,
        _attribute_of(soup, 'meta[property="og:title"]', "content"),
        title.get_text() if title else None,
    ]
    return next((value.strip() for value in candidates if value and value.strip()), "")


def _has_noindex(soup: BeautifulSoup) -> bool:
    directives = (
        _attribute_of(soup, 'meta[name="robots"]', "content"),
        _attribute_of(soup, 'meta[name="googlebot"]', "content"),
    )
    return any("noindex" in (value or "").lower() for value in directives)


def _attribute_of(soup: BeautifulSoup, selector: str, attribute: str) -> str | None:
    element = soup.select_one(selector)
    value = element.get(attribute) if element is not None else None
    return " ".join(value) if isinstance(value, list) else value


# --- Text extraction ----------------------------------------------------------------


def _extract_text(soup: BeautifulSoup) -> str:
    container = next(
        (found for selector in CONTENT_SELECTORS if (found := soup.select_one(selector))), None
    )
    if container is None:
        return ""
    buffer = _LineBuffer()
    _collect_lines(container, buffer)
    return buffer.to_text()


class _LineBuffer:
    """Accumulates output lines; inline text amends the previous line."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def heading(self, level: int, text: str) -> None:
        label = _collapse_spaces(text).strip()
        if label:  # an empty <h2></h2> would become a bare "##"
            self.lines.extend(["", f"{'#' * level} {label}", ""])

    def list_item(self, text: str) -> None:
        self.lines.append(f"- {_collapse_spaces(text).strip()}")

    def blank(self) -> None:
        self.lines.append("")

    def inline(self, text: str) -> None:
        collapsed = _collapse_spaces(text)
        if not collapsed.strip():
            return
        previous = self.lines[-1] if self.lines else ""

        # Continue the current line rather than starting one, so a sentence containing
        # a <strong> or an <a> is not shattered into fragments.
        #
        # Only the *start* of a new line is trimmed, never the end: the trailing space
        # is the word boundary before the next fragment ("Return <b>unopened</b>
        # items" must not become "Returnunopened items"). normalize_text in
        # create_document removes trailing spaces later.
        if previous and not previous.startswith(("#", "- ")):
            self.lines[-1] = _collapse_spaces(previous + collapsed)
        else:
            self.lines.append(collapsed.lstrip())

    def to_text(self) -> str:
        return "\n".join(self.lines)


# A marker on the walk stack meaning "this block element is finished: end the line".
_END_OF_BLOCK = object()


def _collect_lines(container: Tag, buffer: _LineBuffer) -> None:
    """
    Walk the tree in document order, emitting one line per block element.

    An explicit stack rather than recursion, so a pathologically deep page cannot hit
    Python's recursion limit.
    """
    stack: list[object] = list(reversed(container.contents))
    while stack:
        node = stack.pop()
        if node is _END_OF_BLOCK:
            buffer.blank()
            continue

        if isinstance(node, NavigableString):
            # Comments (e.g. Knockout's `<!-- ko if -->`), CDATA, doctype: not content.
            if not isinstance(node, Comment | PreformattedString):
                buffer.inline(str(node))
            continue

        if not isinstance(node, Tag):
            continue
        tag = (node.name or "").lower()

        # Headings and list items are emitted whole, flattening their inline markup.
        if tag in _HEADINGS:
            buffer.heading(int(tag[1]), node.get_text())
            continue
        if tag == "li":
            buffer.list_item(node.get_text())
            continue

        if tag in _BLOCK_ELEMENTS:
            stack.append(_END_OF_BLOCK)
        stack.extend(reversed(node.contents))


def _collapse_spaces(text: str) -> str:
    """Collapse whitespace runs WITHOUT trimming: a trailing space is a word boundary."""
    return re.sub(r"\s+", " ", text)
