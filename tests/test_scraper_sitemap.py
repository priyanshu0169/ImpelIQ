"""Sitemap parsing, index following and gzip support."""

import gzip

import httpx

from shopsage.scraper.fetching import HttpFetcher
from shopsage.scraper.sitemap import collect_sitemap_urls, parse_sitemap


def test_reads_page_locations_from_a_urlset():
    xml = "<urlset><url><loc>https://example.com/a</loc></url><url><loc>https://example.com/b</loc></url></urlset>"
    entries = parse_sitemap(xml)
    assert entries.urls == ["https://example.com/a", "https://example.com/b"]
    assert entries.indexes == []


def test_detects_an_index_by_its_root_element():
    xml = '<?xml version="1.0"?><sitemapindex xmlns="x"><sitemap><loc>https://example.com/one.xml</loc></sitemap></sitemapindex>'
    entries = parse_sitemap(xml)
    assert entries.urls == []
    assert entries.indexes == ["https://example.com/one.xml"]


def test_decodes_entities_and_cdata():
    xml = (
        "<urlset><url><loc>https://example.com/s?a=1&amp;b=2</loc></url>"
        "<url><loc><![CDATA[https://example.com/c]]></loc></url></urlset>"
    )
    assert parse_sitemap(xml).urls == ["https://example.com/s?a=1&b=2", "https://example.com/c"]


def test_dedupes_and_drops_unusable_locations():
    xml = """<urlset>
      <url><loc> https://example.com/a </loc></url>
      <url><loc>https://example.com/a/</loc></url>
      <url><loc>not-a-url</loc></url>
    </urlset>"""
    assert parse_sitemap(xml).urls == ["https://example.com/a"]


def test_copes_with_junk():
    assert parse_sitemap("<html>not a sitemap</html>").urls == []
    assert parse_sitemap(None).urls == []


async def test_follows_a_sitemap_index_and_skips_missing_children():
    files = {
        "https://example.com/sitemap_index.xml": (
            "<sitemapindex>"
            "<sitemap><loc>https://example.com/page-sitemap.xml</loc></sitemap>"
            "<sitemap><loc>https://example.com/post-sitemap.xml</loc></sitemap>"
            "<sitemap><loc>https://example.com/missing.xml</loc></sitemap>"
            "</sitemapindex>"
        ),
        "https://example.com/page-sitemap.xml": "<urlset><url><loc>https://example.com/about/</loc></url></urlset>",
        "https://example.com/post-sitemap.xml": (
            "<urlset><url><loc>https://example.com/blog/a</loc></url>"
            "<url><loc>https://example.com/about</loc></url></urlset>"
        ),
    }

    async def fetch_text(url):
        return files.get(url)

    urls = await collect_sitemap_urls(["https://example.com/sitemap_index.xml"], fetch_text)
    assert urls == ["https://example.com/about", "https://example.com/blog/a"]


async def test_stops_following_indexes_beyond_the_depth_limit():
    def index(target):
        return f"<sitemapindex><sitemap><loc>{target}</loc></sitemap></sitemapindex>"

    files = {
        "https://e.com/0.xml": index("https://e.com/1.xml"),
        "https://e.com/1.xml": index("https://e.com/2.xml"),
        "https://e.com/2.xml": index("https://e.com/3.xml"),
        "https://e.com/3.xml": "<urlset><url><loc>https://e.com/deep</loc></url></urlset>",
    }

    async def fetch_text(url):
        return files.get(url)

    assert await collect_sitemap_urls(["https://e.com/0.xml"], fetch_text) == []


async def test_gzipped_sitemaps_are_decompressed():
    xml = b"<urlset><url><loc>https://example.com/zipped</loc></url></urlset>"

    def handler(request):
        return httpx.Response(
            200, content=gzip.compress(xml), headers={"content-type": "application/x-gzip"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = HttpFetcher(client)
        urls = await collect_sitemap_urls(
            ["https://example.com/sitemap.xml.gz"], fetcher.fetch_text
        )
    assert urls == ["https://example.com/zipped"]
