"""
Preview what the configured website sources produce - a dry run of the crawler.

Embeds nothing, stores nothing, costs nothing but the crawl. Use it to check that
include/exclude patterns do what you meant before running a full ingestion.

    uv run python -m shopsage.scraper [--source ID] [--limit N] [--full] [--verbose]
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from shopsage.documents import Document
from shopsage.logging_setup import configure_logging
from shopsage.scraper.crawler import CrawlError, build_crawlers, preview
from shopsage.site_profile import get_site_profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m shopsage.scraper", description=__doc__)
    parser.add_argument("--source", help="only this content source id")
    parser.add_argument("--limit", type=int, default=10, help="documents to show per source")
    parser.add_argument("--full", action="store_true", help="print whole documents")
    parser.add_argument("--verbose", action="store_true", help="debug logging (skip reasons)")
    options = parser.parse_args(argv)

    configure_logging("DEBUG" if options.verbose else "INFO", "pretty")
    profile = get_site_profile()
    try:
        crawlers = build_crawlers(profile, options.source)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if not crawlers:
        print("No enabled website sources in the site profile.", file=sys.stderr)
        return 1

    limit = max(options.limit, 1)
    for crawler in crawlers:
        try:
            documents = asyncio.run(preview(crawler.config, profile.identity.site_id, limit))
        except CrawlError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        for document in documents:
            _print(document, full=options.full)
    return 0


def _print(document: Document, *, full: bool) -> None:
    body = document.text if full else document.text[:300] + "..."
    print(
        "\n".join(
            [
                "",
                "-" * 78,
                f"{document.content_type.upper()}  {document.title}",
                document.url or document.reference,
                f"id={document.id}  hash={document.content_hash[:20]}...  chars={len(document.text)}",
                "",
                body,
                "",
            ]
        )
    )


if __name__ == "__main__":
    sys.exit(main())
