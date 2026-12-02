"""
End-to-end crawls of fake websites through `WebsiteCrawler.fetch()` (ported from crawl.test.js).

No real network: every site is served by `httpx.MockTransport`.
"""

import json
from pathlib import Path

import httpx
import pytest

from shopsage.scraper import CrawlError, SourceStats, WebsiteCrawler, build_crawlers, preview
from shopsage.site_profile import SiteProfile, WebsiteSource

PROSE = (
    "<p>Unopened items may be returned within thirty days of delivery for a full refund, "
    "provided the packaging is intact and undamaged.</p>"
)


def html_page(body: str, *, title: str = "Page", head: str = "", chrome: str = "") -> str:
    return (
        f'<!doctype html><html lang="en"><head><title>{title}</title>{head}</head>'
        f"<body>{chrome}<main>{body}</main></body></html>"
    )


def prose(word: str) -> str:
    """Distinct body text, so content-hash de-duplication does not merge test pages."""
    return (
        f"<p>{word}: "
        + "This page explains one topic in enough detail to be worth indexing. " * 3
        + "</p>"
    )


class FakeSite:
    """Serves a dict of path -> HTML, plus optional robots.txt / sitemap / redirects."""

    def __init__(self, pages, *, robots=None, sitemaps=None, redirects=None, down=False):
        self.pages = pages
        self.robots = robots
        self.sitemaps = sitemaps or {}
        self.redirects = redirects or {}
        self.down = down
        self.requested: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        if self.down:
            raise httpx.ConnectError("name resolution failed", request=request)
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text=self.robots) if self.robots else httpx.Response(404)
        if path in self.sitemaps:
            return httpx.Response(
                200, text=self.sitemaps[path], headers={"content-type": "application/xml"}
            )
        if path in self.redirects:
            return httpx.Response(301, headers={"location": self.redirects[path]})
        if path.endswith(".pdf"):
            return httpx.Response(
                200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"}
            )
        if path in self.pages:
            return httpx.Response(200, text=self.pages[path], headers={"content-type": "text/html"})
        return httpx.Response(404, text="missing", headers={"content-type": "text/html"})

    def page_requests(self) -> list[str]:
        return [url for url in self.requested if "robots" not in url and "sitemap" not in url]


async def instant(seconds: float) -> None:
    """Skip real waiting (rate limiting, retry backoff) in tests."""


def source(**overrides) -> WebsiteSource:
    options = {
        "id": "help-centre",
        "start_urls": ["https://example.com/help"],
        "requests_per_second": 50,
    }
    return WebsiteSource(**{**options, **overrides})


async def crawl(site: FakeSite, **config):
    async with httpx.AsyncClient(transport=httpx.MockTransport(site.handler)) as client:
        crawler = WebsiteCrawler(source(**config), "demo-store", client=client, sleep=instant)
        documents = [document async for document in crawler.fetch()]
    return documents, crawler


def pages_only(documents):
    return [document for document in documents if document.content_type != "navigation"]


def urls(documents):
    return [document.url for document in pages_only(documents)]


# --- The happy path: a small site with chrome, crawled end to end -----------------------

MENU = """<header><nav><ul>
  <li><a href="/">Home</a></li>
  <li><a href="/services/">Services</a><ul>
    <li><a href="/services/cloud/">Cloud</a></li>
    <li><a href="/services/ai/">AI</a></li>
  </ul></li>
  <li><a href="/blog/first-post/">Blog</a></li>
</ul></nav></header>"""


def four_page_site() -> FakeSite:
    return FakeSite(
        {
            "/": html_page("<h1>Welcome</h1>" + prose("home"), chrome=MENU),
            # Keys are the paths the crawler requests: normalised, so no trailing slash.
            "/services/cloud": html_page(
                "<h1>Cloud</h1><h2>Migration</h2>" + prose("cloud"),
                chrome=MENU,
                head='<meta name="description" content="Cloud services help organisations migrate and operate platforms securely.">',
            ),
            "/services/ai": html_page("<h1>AI</h1>" + prose("ai"), chrome=MENU),
            "/blog/first-post": html_page(
                "<h1>Blog</h1>" + prose("blog") + '<a href="/brochure.pdf">PDF</a>', chrome=MENU
            ),
        }
    )


async def test_end_to_end_crawl_of_a_small_site():
    site = four_page_site()
    documents, crawler = await crawl(
        site,
        start_urls=["https://example.com/"],
        classify=[{"pattern": "/blog/", "contentType": "blog"}],
    )

    pages = pages_only(documents)
    # /services (a 404) and /brochure.pdf (not HTML) are visited but skipped.
    assert [document.url for document in pages] == [
        "https://example.com/",
        "https://example.com/services/cloud",
        "https://example.com/services/ai",
        "https://example.com/blog/first-post",
    ]

    home = pages[0]
    assert home.site_id == "demo-store"
    assert home.source_id == "help-centre"
    assert home.source_type == "website"
    assert home.reference == home.url
    assert home.id.startswith("doc_")
    assert home.content_hash.startswith("sha256:")
    assert home.locale == "en"
    assert home.metadata["depth"] == 0
    assert "Services" not in home.text, "navigation chrome must be stripped from page text"

    cloud = pages[1]
    assert cloud.title == "Cloud"
    assert "## Migration" in cloud.text.split("\n")
    assert cloud.metadata["depth"] == 1
    assert cloud.metadata["description"].startswith("Cloud services")
    assert pages[3].content_type == "blog"

    # Navigation documents come last, one per menu section, described from crawled pages.
    navigation = [document for document in documents if document.content_type == "navigation"]
    assert documents[-len(navigation) :] == navigation
    services = next(document for document in navigation if document.title == "Services")
    assert services.url is None
    assert services.reference == "https://example.com#navigation/primary/services"
    assert "- Cloud - Cloud services help organisations" in services.text
    # Cloud from its meta description; AI from its leading prose (it has no meta description).
    assert "- AI - ai: This page explains" in services.text
    assert services.metadata["described_count"] == 2

    assert crawler.stats() == SourceStats(emitted=len(documents), skipped=2, failed=0)
    assert crawler.id == "help-centre"
    assert crawler.type == "website"


async def test_follows_links_breadth_first_within_max_depth():
    site = FakeSite(
        {
            "/help": html_page('<a href="/help/returns">Returns</a>' + prose("a")),
            "/help/returns": html_page('<a href="/help/returns/eu">EU</a>' + prose("b")),
            "/help/returns/eu": html_page(prose("c")),
        }
    )
    documents, _ = await crawl(site, max_depth=1)
    assert urls(documents) == ["https://example.com/help", "https://example.com/help/returns"]


async def test_stops_at_max_pages():
    links = '<a href="/a">a</a><a href="/b">b</a><a href="/c">c</a>'
    site = FakeSite(
        {"/help": html_page(links + prose("h")), **{f"/{p}": html_page(prose(p)) for p in "abc"}}
    )
    documents, _ = await crawl(site, max_pages=2)
    assert len(pages_only(documents)) == 2
    assert len(site.page_requests()) == 2


async def test_never_visits_the_same_url_twice_however_spelled():
    site = FakeSite(
        {
            "/help": html_page(
                '<a href="/help/">s</a><a href="/help#top">s</a><a href="/help?utm_source=x">s</a>'
                + PROSE
            )
        }
    )
    await crawl(site)
    assert len(site.page_requests()) == 1


async def test_applies_exclude_patterns_and_stays_on_allowed_hosts():
    site = FakeSite(
        {
            "/help": html_page(
                '<a href="/checkout">C</a><a href="https://elsewhere.test/page">Away</a>' + PROSE
            ),
            "/checkout": html_page(prose("checkout")),
        }
    )
    documents, _ = await crawl(site, exclude=["/checkout"])
    assert urls(documents) == ["https://example.com/help"]
    assert not any("elsewhere.test" in url for url in site.requested)
    assert not any("/checkout" in url for url in site.requested)


async def test_a_redirect_off_host_does_not_become_a_document():
    site = FakeSite({}, redirects={"/help/legacy": "https://elsewhere.test/product"})
    site.pages = {}

    def handler(request):
        if request.url.host == "elsewhere.test":
            return httpx.Response(
                200,
                text=html_page(PROSE + '<a href="/more">m</a>'),
                headers={"content-type": "text/html"},
            )
        return site.handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        crawler = WebsiteCrawler(
            source(start_urls=["https://example.com/help/legacy"]),
            "demo-store",
            client=client,
            sleep=instant,
        )
        documents = [document async for document in crawler.fetch()]

    assert documents == []
    assert crawler.stats() == SourceStats(emitted=0, skipped=1, failed=0)


async def test_a_redirect_within_allowed_hosts_is_kept():
    # The redirect target keeps its trailing slash: the server, not the crawler, chose it.
    site = FakeSite(
        {"/help/moved/": html_page(PROSE)},
        redirects={"/help/old": "https://example.com/help/moved/"},
    )
    documents, _ = await crawl(
        site, start_urls=["https://www.example.com/help/old"], allowed_hosts=["example.com"]
    )
    assert urls(documents) == ["https://example.com/help/moved"]


# --- robots.txt ---------------------------------------------------------------------------


async def test_honours_robots_disallow_with_wildcards():
    site = FakeSite(
        {
            "/help": html_page(
                '<a href="/private/x">P</a><a href="/files/a.pdf">F</a><a href="/ok">O</a>'
                + prose("h")
            ),
            "/private/x": html_page(prose("p")),
            "/ok": html_page(prose("o")),
        },
        robots="User-agent: *\nDisallow: /private\nDisallow: /*.pdf$",
    )
    documents, crawler = await crawl(site)
    assert urls(documents) == ["https://example.com/help", "https://example.com/ok"]
    assert not any("/private/" in url or ".pdf" in url for url in site.requested)
    assert crawler.stats().skipped == 2


async def test_robots_can_be_switched_off_by_configuration():
    site = FakeSite({"/help": html_page(PROSE)}, robots="User-agent: *\nDisallow: /")
    documents, _ = await crawl(site, respect_robots_txt=False)
    assert len(pages_only(documents)) == 1
    assert not any("robots.txt" in url for url in site.requested)


async def test_robots_crawl_delay_slows_the_crawl():
    site = FakeSite(
        {"/help": html_page('<a href="/next">N</a>' + prose("h")), "/next": html_page(prose("n"))},
        robots="User-agent: *\nCrawl-delay: 4",
    )
    waits: list[float] = []

    async def record(seconds: float) -> None:
        waits.append(seconds)

    async with httpx.AsyncClient(transport=httpx.MockTransport(site.handler)) as client:
        crawler = WebsiteCrawler(source(), "s", client=client, sleep=record)
        _ = [document async for document in crawler.fetch()]
    # 50 requests/second configured, but the site asked for one every 4 seconds.
    assert waits and max(waits) > 3.5


# --- Sitemaps -----------------------------------------------------------------------------


async def test_seeds_from_a_sitemap_index_at_depth_zero():
    site = FakeSite(
        {"/help": html_page(prose("help")), "/deep/page": html_page(prose("deep"))},
        sitemaps={
            "/sitemap_index.xml": "<sitemapindex><sitemap><loc>https://example.com/page-sitemap.xml</loc></sitemap></sitemapindex>",
            "/page-sitemap.xml": "<urlset><url><loc>https://example.com/deep/page/</loc></url></urlset>",
        },
    )
    documents, _ = await crawl(
        site, sitemaps=["https://example.com/sitemap_index.xml"], max_depth=0
    )
    assert urls(documents) == ["https://example.com/help", "https://example.com/deep/page"]


async def test_start_urls_are_crawled_before_sitemap_urls():
    site = FakeSite(
        {
            "/policies/returns": html_page(prose("returns")),
            "/filler/a": html_page(prose("a")),
            "/filler/b": html_page(prose("b")),
        },
        sitemaps={
            "/sitemap.xml": "<urlset><url><loc>https://example.com/filler/a</loc></url><url><loc>https://example.com/filler/b</loc></url></urlset>"
        },
    )
    documents, _ = await crawl(
        site,
        start_urls=["https://example.com/policies/returns"],
        sitemaps=["https://example.com/sitemap.xml"],
        max_pages=2,
        max_depth=0,
    )
    assert urls(documents)[0] == "https://example.com/policies/returns"


async def test_degrades_to_link_discovery_when_a_sitemap_is_missing():
    site = FakeSite({"/help": html_page(PROSE)})
    documents, _ = await crawl(site, sitemaps=["https://example.com/sitemap.xml"])
    assert len(pages_only(documents)) == 1


# --- Resilience ---------------------------------------------------------------------------


async def test_counts_a_broken_page_and_carries_on():
    site = FakeSite(
        {
            "/help": html_page('<a href="/gone">G</a><a href="/ok">O</a>' + prose("h")),
            "/ok": html_page(prose("o")),
        }
    )
    documents, crawler = await crawl(site)
    assert len(pages_only(documents)) == 2
    assert crawler.stats().skipped == 1


async def test_a_network_error_on_one_page_is_counted_not_raised():
    site = FakeSite(
        {
            "/help": html_page('<a href="/flaky">F</a><a href="/ok">O</a>' + prose("h")),
            "/ok": html_page(prose("o")),
        }
    )

    def handler(request):
        if request.url.path == "/flaky":
            raise httpx.ReadTimeout("timed out", request=request)
        return site.handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        crawler = WebsiteCrawler(source(), "s", client=client, sleep=instant)
        documents = [document async for document in crawler.fetch()]
    assert urls(documents) == ["https://example.com/help", "https://example.com/ok"]
    assert crawler.stats().failed == 1


async def test_skips_noindex_thin_and_duplicate_pages():
    site = FakeSite(
        {
            "/help": html_page(
                '<a href="/hidden">H</a><a href="/thin">T</a><a href="/copy">C</a>' + PROSE
            ),
            "/hidden": html_page(prose("hidden"), head='<meta name="robots" content="noindex">'),
            "/thin": html_page("<p>Hi.</p>"),
            "/copy": html_page(
                '<a href="/hidden">H</a><a href="/thin">T</a><a href="/copy">C</a>' + PROSE
            ),
        }
    )
    documents, crawler = await crawl(site)
    assert urls(documents) == ["https://example.com/help"]
    assert crawler.stats() == SourceStats(emitted=1, skipped=3, failed=0)


async def test_truncates_to_max_document_characters():
    long_body = "".join(f"<p>Paragraph {i} " + "words " * 40 + "</p>" for i in range(40))
    site = FakeSite({"/help": html_page(long_body)})
    documents, _ = await crawl(site, max_document_characters=1000)
    assert len(pages_only(documents)[0].text) <= 1000


async def test_raises_when_every_start_url_is_unreachable():
    site = FakeSite({}, down=True)
    with pytest.raises(CrawlError, match="could be reached"):
        await crawl(site, start_urls=["https://example.com/a", "https://example.com/b"])


async def test_raises_when_there_is_nothing_to_crawl():
    site = FakeSite({})
    with pytest.raises(CrawlError, match="nothing to crawl"):
        await crawl(site, start_urls=[], sitemaps=["https://example.com/sitemap.xml"])


async def test_stats_are_a_copy_and_reported_after_iteration():
    site = FakeSite({"/help": html_page(PROSE)})
    _, crawler = await crawl(site)
    stats = crawler.stats()
    stats.emitted = 99
    assert crawler.stats().emitted == 1


# --- build_crawlers and preview -----------------------------------------------------------


def profile_with(sources) -> SiteProfile:
    return SiteProfile.model_validate(
        {
            "identity": {"siteId": "demo", "companyName": "Demo", "assistantName": "Sage"},
            "prompts": {
                "systemPrompt": "You are a helpful assistant for this website.",
                "welcomeMessage": "Hi",
                "fallbackMessage": "Oops",
                "noAnswerMessage": "Not found",
            },
            "integrations": {"backendUrl": "http://localhost"},
            "content": {"sources": sources},
        }
    )


def test_build_crawlers_returns_enabled_sources_only():
    profile = profile_with(
        [
            {"id": "a", "startUrls": ["https://a.test/"]},
            {"id": "b", "startUrls": ["https://b.test/"], "enabled": False},
        ]
    )
    crawlers = build_crawlers(profile)
    assert [crawler.id for crawler in crawlers] == ["a"]
    assert crawlers[0].site_id == "demo"
    assert [crawler.id for crawler in build_crawlers(profile, "a")] == ["a"]
    with pytest.raises(ValueError, match="does not exist"):
        build_crawlers(profile, "nope")
    with pytest.raises(ValueError, match="disabled"):
        build_crawlers(profile, "b")


def test_build_crawlers_accepts_the_real_site_profile():
    path = Path(__file__).resolve().parents[1] / "config" / "site-profile.json"
    profile = SiteProfile.model_validate(json.loads(path.read_text(encoding="utf-8")))
    (crawler,) = build_crawlers(profile)
    assert crawler.id == "acme-learning-website"
    assert crawler._url_filter.is_crawlable("https://acme-learning.example/services/cloud")
    assert not crawler._url_filter.is_crawlable("https://acme-learning.example/blog/tag/ai")


async def test_preview_stops_after_limit_documents():
    links = "".join(f'<a href="/{p}">{p}</a>' for p in "abcdef")
    site = FakeSite(
        {"/help": html_page(links + prose("h")), **{f"/{p}": html_page(prose(p)) for p in "abcdef"}}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(site.handler)) as client:
        documents = await preview(source(), "demo-store", limit=2, client=client)
    assert len(documents) == 2
    assert len(site.page_requests()) == 2, "the crawl must stop once enough documents were produced"
