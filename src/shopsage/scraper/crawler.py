"""
The website crawler: one configured website source -> a stream of Documents.

Every behavioural decision - where to start, what to follow, how fast, how deep, how
to classify - comes from the `WebsiteSource` section of the site profile. Nothing in
this package names a company, a path or a URL layout.

How a crawl runs:

1. Read robots.txt for every seed origin (unless the profile says not to).
2. Seed the frontier: start URLs first, then sitemap URLs, all at depth 0.
3. Breadth-first: fetch a page, yield its Document, queue its in-scope links.
4. At the end, yield one "navigation" document per menu section of the site.

Failure policy - the important part for a 1700-page crawl:

* A **page-level** problem (404, PDF, timeout on one URL, a parse bug on odd markup)
  is counted in `stats()` and logged, never raised. One bad page must not abort the run.
* A **run-level** problem raises `CrawlError`: when every start URL is unreachable
  (or nothing at all could be reached), the site is down or misconfigured, and a run
  that "succeeded" with zero documents would let ingestion prune the whole corpus.
"""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace

import httpx

from shopsage.documents import Document
from shopsage.logging_setup import get_logger
from shopsage.scraper.fetching import (
    USER_AGENT,
    FetchedPage,
    FetchError,
    HttpFetcher,
    RateLimiter,
    create_http_client,
)
from shopsage.scraper.html_document import parse_html_page
from shopsage.scraper.navigation import (
    NavigationLink,
    build_navigation_documents,
    description_of,
)
from shopsage.scraper.page_document import page_to_document
from shopsage.scraper.robots import ALLOW_EVERYTHING, RobotsRules, merge_robots, parse_robots
from shopsage.scraper.sitemap import collect_sitemap_urls
from shopsage.scraper.urls import FrontierEntry, UrlFilter, normalize_url, origin_of, path_of
from shopsage.site_profile import SiteProfile, WebsiteSource

logger = get_logger(__name__)

Sleep = Callable[[float], Awaitable[None]]


class CrawlError(Exception):
    """The crawl as a whole failed (e.g. the site is unreachable) - not one page."""


@dataclass
class SourceStats:
    emitted: int = 0  # documents yielded (pages + navigation sections)
    skipped: int = 0  # routine non-documents: 404, non-HTML, noindex, duplicate, robots, ...
    failed: int = 0  # pages that could not be fetched or processed because of an error


@dataclass
class _Outcome:
    """What visiting one page produced."""

    document: Document | None = None
    links: list[str] = field(default_factory=list)
    navigation: list[NavigationLink] = field(default_factory=list)
    reached: bool = True  # False when the server could not be reached at all


@dataclass
class _Menu:
    navigation: list[NavigationLink]
    page_url: str


class WebsiteCrawler:
    """
    A content source for one website.

    `fetch()` is an async generator: documents stream out as pages are crawled, so a
    run that fails on page 400 has still produced 399 usable documents, and progress
    is visible while it happens. Read `stats()` after iterating.
    """

    type: str = "website"

    def __init__(
        self,
        config: WebsiteSource,
        site_id: str,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Sleep | None = None,  # injection seam for tests: skip real waiting
    ) -> None:
        self.config = config
        self.site_id = site_id
        self.id: str = config.id
        self._client = client
        self._sleep = sleep
        self._stats = SourceStats()
        self._url_filter = UrlFilter(
            start_urls=config.start_urls,
            sitemaps=config.sitemaps,
            include=config.include,
            exclude=config.exclude,
            allowed_hosts=config.allowed_hosts,
        )

    def stats(self) -> SourceStats:
        """A copy of the counters, so a caller cannot change the crawler's own."""
        return replace(self._stats)

    async def fetch(self) -> AsyncIterator[Document]:
        """Crawl the site breadth-first, yielding Documents as they are found."""
        self._stats = SourceStats()
        async with self._client_scope() as client:
            fetcher = HttpFetcher(client, **self._sleep_kwargs())
            async for document in self._crawl(fetcher):
                yield document

    # --- The crawl loop ------------------------------------------------------------

    async def _crawl(self, fetcher: HttpFetcher) -> AsyncIterator[Document]:
        config, stats = self.config, self._stats

        robots = await self._load_robots(fetcher)
        # Built once robots.txt is read: a site's own Crawl-delay may require a slower
        # rate than the profile configured. Sitemap requests are spaced too.
        fetcher.limiter = RateLimiter(self._effective_rate(robots), **self._sleep_kwargs())

        frontier = deque(await self._build_frontier(fetcher, robots))
        if not frontier:
            raise CrawlError(
                f"source '{self.id}' has nothing to crawl: no start URL is usable and "
                "no sitemap yielded an in-scope URL"
            )

        seen = {entry.url for entry in frontier}
        start_urls = {url for url in map(normalize_url, config.start_urls) if url}
        pending_starts = {entry.url for entry in frontier if entry.url in start_urls}
        start_unreachable = 0
        responses = 0  # pages for which the server answered at all
        visited = 0
        emitted_hashes: set[str] = set()
        # One page's menu, not a merge of all of them: chrome is identical on every
        # page, and merging would let one page's sidebar contaminate the offering.
        menu: _Menu | None = None
        descriptions: dict[str, str] = {}

        self._log(
            "info",
            "crawl started",
            seeds=len(frontier),
            allowed_hosts=",".join(self._url_filter.allowed_hosts),
            max_pages=config.max_pages,
            max_depth=config.max_depth,
        )

        while frontier and visited < config.max_pages:
            entry = frontier.popleft()
            is_start = entry.url in pending_starts
            pending_starts.discard(entry.url)

            if not robots.is_allowed(path_of(entry.url)):
                stats.skipped += 1
                self._log("debug", "page skipped", url=entry.url, reason="robots-disallowed")
                continue

            visited += 1
            outcome = await self._visit(fetcher, entry)
            responses += outcome.reached
            start_unreachable += is_start and not outcome.reached

            # Run-level failure: every start URL has now been tried and none of them,
            # nor anything else, answered. The site is down or the config is wrong.
            if is_start and not pending_starts and responses == 0 and start_unreachable:
                raise CrawlError(
                    f"source '{self.id}': none of the {start_unreachable} start URL(s) "
                    "could be reached; is the site up and the URL correct?"
                )

            document = self._record(outcome, entry.url, emitted_hashes)
            if menu is None and outcome.navigation:
                menu = _Menu(outcome.navigation, entry.url)
            if document is not None:
                if (description := description_of(document)) is not None:
                    descriptions[document.url or document.reference] = description
                yield document

            self._enqueue(frontier, seen, outcome.links, entry)

        if visited > 0 and responses == 0:
            raise CrawlError(f"source '{self.id}': no page could be reached ({visited} tried)")

        # Navigation documents come last: their descriptions are drawn from the pages
        # this run just crawled, so there is nothing to draw on until the frontier is
        # drained. From here on they are ordinary documents in the same pipeline.
        for document in self._navigation_documents(menu, descriptions):
            stats.emitted += 1
            yield document

        self._log(
            "info",
            "crawl finished",
            visited=visited,
            emitted=stats.emitted,
            skipped=stats.skipped,
            failed=stats.failed,
            remaining_in_frontier=len(frontier),
        )

    async def _visit(self, fetcher: HttpFetcher, entry: FrontierEntry) -> _Outcome:
        """Fetch and convert one page. Never raises for a page-level problem."""
        try:
            fetched = await fetcher.fetch_page(entry.url)
            if fetched is None:
                self._stats.skipped += 1
                self._log("debug", "page skipped", url=entry.url, reason="not fetched as a page")
                return _Outcome()
            return self._convert(entry, fetched)
        except FetchError as error:
            self._stats.failed += 1
            self._log("warning", "page failed", url=entry.url, error=str(error))
            return _Outcome(reached=False)
        except Exception as error:
            # A parser or conversion bug on one odd page must not abandon a large crawl.
            # (Cancellation is a BaseException and still propagates.)
            self._stats.failed += 1
            logger.warning(
                "page failed",
                exc_info=True,
                extra={"fields": {"source_id": self.id, "url": entry.url, "error": repr(error)}},
            )
            return _Outcome()

    def _convert(self, entry: FrontierEntry, fetched: FetchedPage) -> _Outcome:
        """Parse a fetched page and turn it into a Document, logging why if it is not one."""
        final_url = normalize_url(fetched.final_url) or entry.url

        # A redirect can carry a request out of scope: an on-host legacy path that 301s
        # to another domain would otherwise produce a document named after that domain.
        # `is_crawlable` (not a bare host check) also refuses a redirect into an
        # excluded path, while www -> apex still passes.
        if not self._url_filter.is_crawlable(final_url):
            self._stats.skipped += 1
            self._log(
                "debug",
                "page skipped",
                url=entry.url,
                reason="redirected outside the crawl scope",
                final_url=final_url,
            )
            # No links either: following links from an out-of-scope page is how one
            # stray redirect turns into a crawl of somebody else's site.
            return _Outcome()

        page = parse_html_page(
            fetched.html,
            event_date_selector=self.config.event_date_selector,
            webinar_date_selector=self.config.webinar_date_selector,
        )
        document = page_to_document(
            page,
            url=final_url,
            site_id=self.site_id,
            source_id=self.id,
            default_content_type=self.config.content_type,
            classify=self.config.classify,
            max_document_characters=self.config.max_document_characters,
            last_modified=fetched.last_modified,
            depth=entry.depth,
            untrusted_dates=self.config.untrusted_date_ranges,
        )
        if document is None:
            self._stats.skipped += 1
            self._log(
                "debug",
                "page skipped",
                url=entry.url,
                reason="noindex" if page.noindex else "too little text",
                text_length=len(page.text.strip()),
            )
        return _Outcome(document=document, links=page.links, navigation=page.navigation)

    def _record(self, outcome: _Outcome, url: str, emitted_hashes: set[str]) -> Document | None:
        """
        Emit the page's document unless identical content was already emitted.

        Two URLs with byte-identical content are one document - common when a site
        exposes one page under several paths - and embedding it twice costs money and
        crowds out other results.
        """
        document = outcome.document
        if document is None:
            return None
        if document.content_hash in emitted_hashes:
            self._stats.skipped += 1
            self._log("debug", "page skipped", url=url, reason="duplicate content")
            return None
        emitted_hashes.add(document.content_hash)
        self._stats.emitted += 1
        return document

    def _enqueue(
        self, frontier: deque[FrontierEntry], seen: set[str], links: list[str], entry: FrontierEntry
    ) -> None:
        if entry.depth >= self.config.max_depth:
            return
        for href in links:
            url = normalize_url(href, entry.url)
            if url is None or url in seen or not self._url_filter.is_crawlable(url):
                continue
            seen.add(url)
            frontier.append(FrontierEntry(url, entry.depth + 1))

    def _navigation_documents(
        self, menu: _Menu | None, descriptions: dict[str, str]
    ) -> list[Document]:
        """
        Build the navigation documents, if a menu was found.

        A site with no recognisable navigation logs a warning rather than failing: the
        page corpus is still complete, and an aborted crawl would be a worse outcome
        than an assistant that cannot list services as a set.
        """
        if menu is None:
            self._log(
                "warning",
                "no navigation found",
                consequence="the assistant cannot list what the site offers as a set",
            )
            return []

        documents = build_navigation_documents(
            navigation=menu.navigation,
            page_url=menu.page_url,
            descriptions=descriptions,
            site_id=self.site_id,
            source_id=self.id,
        )
        self._log(
            "info",
            "navigation extracted",
            read_from=menu.page_url,
            links=len(menu.navigation),
            sections=len(documents),
            described=sum(int(doc.metadata.get("described_count", 0)) for doc in documents),
        )
        return documents

    # --- Seeding -------------------------------------------------------------------

    async def _build_frontier(
        self, fetcher: HttpFetcher, robots: RobotsRules
    ) -> list[FrontierEntry]:
        """
        Seed the frontier: start URLs first, then sitemap URLs, all at depth 0.

        Start URLs first is load-bearing: the frontier is a FIFO queue bounded by
        `max_pages`, so with a sitemap larger than that bound, a start URL appended
        after it would never be reached. An operator naming a URL means it.

        Sitemap URLs are depth 0 so a sitemap-listed page is never dropped for being
        "too deep" - the site already told us it matters.
        """
        config = self.config
        declared = list(robots.sitemaps) if config.respect_robots_txt else []
        sitemap_urls = await collect_sitemap_urls([*config.sitemaps, *declared], fetcher.fetch_text)

        start_urls = [url for url in map(normalize_url, config.start_urls) if url]
        sitemap_seeds = [url for url in map(normalize_url, sitemap_urls) if url]
        explicit = set(start_urls)

        # Start URLs bypass include/exclude: an operator naming a URL explicitly means it.
        seeds = dict.fromkeys([*start_urls, *sitemap_seeds])  # unique, in order
        return [
            FrontierEntry(url, 0)
            for url in seeds
            if url in explicit or self._url_filter.is_crawlable(url)
        ]

    async def _load_robots(self, fetcher: HttpFetcher) -> RobotsRules:
        if not self.config.respect_robots_txt:
            self._log(
                "warning",
                "robots.txt is being ignored by configuration",
                remediation="only appropriate for a site you own",
            )
            return ALLOW_EVERYTHING

        seeds = [*self.config.start_urls, *self.config.sitemaps]
        origins = dict.fromkeys(origin_of(url) for url in map(normalize_url, seeds) if url)
        rules = []
        for origin in origins:
            contents = await fetcher.fetch_text(f"{origin}/robots.txt")
            rules.append(parse_robots(contents or "", USER_AGENT))
        return merge_robots(rules)

    def _effective_rate(self, robots: RobotsRules) -> float:
        """
        Honour the site's own Crawl-delay when it asks for less than we configured.

        The configured rate is a ceiling, never an entitlement: we go slower if asked,
        never faster. Parsing the directive and then ignoring it is how crawlers get
        blocked.
        """
        configured = self.config.requests_per_second
        delay = robots.crawl_delay_seconds
        if delay is None or delay <= 0:
            return configured
        requested = 1 / delay
        if requested >= configured:
            return configured
        self._log(
            "info",
            "honouring robots.txt crawl-delay",
            crawl_delay_seconds=delay,
            configured_requests_per_second=configured,
            effective_requests_per_second=requested,
        )
        return requested

    # --- Plumbing ------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _client_scope(self) -> AsyncIterator[httpx.AsyncClient]:
        """Use the caller's client as-is, or create (and close) our own."""
        if self._client is not None:
            yield self._client
            return
        async with create_http_client() as client:
            yield client

    def _sleep_kwargs(self) -> dict:
        return {} if self._sleep is None else {"sleep": self._sleep}

    def _log(self, level: str, message: str, **fields: object) -> None:
        getattr(logger, level)(message, extra={"fields": {"source_id": self.id, **fields}})


def build_crawlers(profile: SiteProfile, source_id: str | None = None) -> list[WebsiteCrawler]:
    """
    One crawler per enabled website source in the profile.

    With `source_id`, only that source - and a ValueError if it does not exist or is
    disabled, because silently crawling nothing would look like an empty website.
    """
    site_id = profile.identity.site_id
    sources = profile.content.sources
    enabled = [source for source in sources if source.enabled and source.type == "website"]

    if source_id is None:
        return [WebsiteCrawler(source, site_id) for source in enabled]

    chosen = [source for source in enabled if source.id == source_id]
    if not chosen:
        known = ", ".join(source.id for source in enabled) or "(none)"
        disabled = any(source.id == source_id for source in sources)
        state = "is disabled" if disabled else "does not exist"
        raise ValueError(f"content source '{source_id}' {state}; enabled sources: {known}")
    return [WebsiteCrawler(chosen[0], site_id)]


async def preview(
    config: WebsiteSource,
    site_id: str,
    limit: int = 5,
    *,
    client: httpx.AsyncClient | None = None,
) -> list[Document]:
    """
    A dry run: crawl until `limit` documents have been produced, and return them.

    Embeds nothing and stores nothing. It exists because include/exclude patterns are
    the hardest part of onboarding a site to get right, and the alternative way to
    find out whether they work is a full ingestion followed by inspecting a vector store.

    Note that navigation documents are produced at the *end* of a crawl, so a preview
    that stops early will not show them.
    """
    crawler = WebsiteCrawler(config, site_id, client=client)
    documents: list[Document] = []
    if limit <= 0:
        return documents

    # `aclosing` stops the crawl (and closes its HTTP client) as soon as we have enough.
    async with contextlib.aclosing(crawler.fetch()) as stream:
        async for document in stream:
            documents.append(document)
            if len(documents) >= limit:
                break

    stats = crawler.stats()
    logger.info(
        "preview finished",
        extra={
            "fields": {
                "source_id": crawler.id,
                "shown": len(documents),
                "emitted": stats.emitted,
                "skipped": stats.skipped,
                "failed": stats.failed,
            }
        },
    )
    return documents
