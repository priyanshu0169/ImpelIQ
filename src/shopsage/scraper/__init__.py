"""
The website crawler: turns a `WebsiteSource` from the site profile into Documents.

Everything a crawl does - seeds, sitemaps, include/exclude patterns, depth, page
ceiling, rate, classification - comes from the site profile, so this package names
no company, no path and no URL layout.

    crawlers = build_crawlers(get_site_profile())
    async for document in crawlers[0].fetch():
        ...
    print(crawlers[0].stats())

Dry run from the command line:  python -m shopsage.scraper --limit 5
"""

from shopsage.scraper.crawler import (
    CrawlError,
    SourceStats,
    WebsiteCrawler,
    build_crawlers,
    preview,
)
from shopsage.scraper.fetching import USER_AGENT

# The registry key this source type answers to (matches WebsiteSource.type).
WEBSITE_SOURCE_TYPE = "website"

__all__ = [
    "USER_AGENT",
    "WEBSITE_SOURCE_TYPE",
    "CrawlError",
    "SourceStats",
    "WebsiteCrawler",
    "build_crawlers",
    "preview",
]
