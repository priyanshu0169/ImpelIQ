"""
Sitemaps: turn `sitemap.xml` (and sitemap indexes) into a list of page URLs.

Deliberately read with a regular expression, not an XML parser. A sitemap's whole
useful content is its `<loc>` elements; the format has no attributes or namespaces
that change their meaning, and a full XML parser would add attack surface (entity
expansion) for no benefit. `<lastmod>` is ignored for now - it only becomes useful
for incremental crawls, which need a stored high-water mark that does not exist yet.

Whether a document is an index is decided by its root element, not guessed from the
URL: plenty of sites serve an index from a path called `sitemap.xml`.
"""

from __future__ import annotations

import html
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

from shopsage.logging_setup import get_logger
from shopsage.scraper.urls import normalize_url

logger = get_logger(__name__)

# An index pointing at an index pointing at an index ... stops here.
MAX_INDEX_DEPTH = 2

_LOC = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.IGNORECASE | re.DOTALL)
_INDEX_ROOT = re.compile(r"<sitemapindex[\s>]", re.IGNORECASE)
# The five entities XML defines - nothing else is legal inside a <loc>.
_XML_ENTITIES = re.compile(r"&(lt|gt|quot|apos|amp);")


@dataclass(frozen=True)
class SitemapEntries:
    urls: list[str]  # page URLs found
    indexes: list[str]  # nested sitemap URLs found (when this was a sitemap index)


def parse_sitemap(xml: str | None) -> SitemapEntries:
    """Extract the locations from a sitemap or a sitemap index."""
    if not isinstance(xml, str):
        return SitemapEntries(urls=[], indexes=[])

    locations = (normalize_url(_decode_entities(match.strip())) for match in _LOC.findall(xml))
    unique = list(dict.fromkeys(url for url in locations if url))  # de-duplicate, keep order

    if _INDEX_ROOT.search(xml):
        return SitemapEntries(urls=[], indexes=unique)
    return SitemapEntries(urls=unique, indexes=[])


async def collect_sitemap_urls(
    sitemaps: Iterable[str],
    fetch_text: Callable[[str], Awaitable[str | None]],
) -> list[str]:
    """
    Resolve sitemaps to page URLs, following sitemap indexes up to MAX_INDEX_DEPTH.

    A sitemap that cannot be fetched is **skipped with a warning**, not raised.
    Sitemaps are an optimisation for discovery: without one the crawl falls back to
    following links, which is a degraded run rather than a failed one.
    """
    pages: dict[str, None] = {}  # an ordered set
    visited: set[str] = set()
    frontier = [url for url in (normalize_url(sitemap) for sitemap in sitemaps) if url]

    depth = 0
    while depth <= MAX_INDEX_DEPTH and frontier:
        nested: list[str] = []
        for url in frontier:
            if url in visited:
                continue
            visited.add(url)

            xml = await fetch_text(url)
            if xml is None:
                logger.warning(
                    "sitemap unavailable, falling back to link discovery",
                    extra={"fields": {"sitemap": url}},
                )
                continue

            entries = parse_sitemap(xml)
            pages.update(dict.fromkeys(entries.urls))
            nested.extend(entries.indexes)
        frontier = nested
        depth += 1

    return list(pages)


def _decode_entities(value: str) -> str:
    # Some generators wrap the URL in CDATA; its contents are already literal text.
    if value.startswith("<![CDATA[") and value.endswith("]]>"):
        return value[len("<![CDATA[") : -len("]]>")].strip()
    # Only the XML entities, in one pass, so "&amp;lt;" correctly becomes "&lt;".
    return _XML_ENTITIES.sub(lambda match: html.unescape(match.group(0)), value)
