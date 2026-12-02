"""URL normalisation, scope filtering and classification (ported from url-handling.test.js)."""

import pytest

from shopsage.scraper.urls import UrlFilter, classify_url, normalize_url, origin_of
from shopsage.site_profile import ClassifyRule

# --- normalize_url ----------------------------------------------------------------------


def test_drops_the_fragment():
    assert normalize_url("https://example.com/help#top") == "https://example.com/help"


def test_drops_trailing_slash_but_keeps_the_root():
    assert normalize_url("https://example.com/help/") == "https://example.com/help"
    assert normalize_url("https://example.com/") == "https://example.com/"
    assert normalize_url("https://example.com") == "https://example.com/"


def test_lower_cases_the_host_and_leaves_the_path_alone():
    assert normalize_url("https://EXAMPLE.com/Help") == "https://example.com/Help"


def test_drops_tracking_parameters():
    assert (
        normalize_url("https://example.com/help?utm_source=news&gclid=123&fbclid=x&ref=y")
        == "https://example.com/help"
    )


def test_keeps_a_query_that_identifies_content():
    assert normalize_url("https://example.com/blog?page=2") == "https://example.com/blog?page=2"


def test_sorts_query_keys():
    assert normalize_url("https://example.com/s?b=2&a=1") == normalize_url(
        "https://example.com/s?a=1&b=2"
    )
    assert normalize_url("https://example.com/s?b=2&a=1") == "https://example.com/s?a=1&b=2"


def test_resolves_a_relative_href_against_its_page():
    assert (
        normalize_url("../returns", "https://example.com/help/shipping")
        == "https://example.com/returns"
    )
    assert normalize_url("/a/b/", "https://example.com/x") == "https://example.com/a/b"


@pytest.mark.parametrize(
    "href", ["mailto:a@b.com", "tel:+1", "javascript:void(0)", "data:text/html,x", "ftp://x.test/"]
)
def test_rejects_non_http_schemes(href):
    assert normalize_url(href) is None


def test_rejects_unparsable_values():
    assert normalize_url("not a url") is None
    assert normalize_url("") is None
    assert normalize_url(None) is None


def test_collapses_four_spellings_of_one_page():
    variants = {
        normalize_url(url)
        for url in [
            "https://example.com/help",
            "https://example.com/help/",
            "https://example.com/help#section",
            "https://example.com/help?utm_campaign=x",
        ]
    }
    assert variants == {"https://example.com/help"}


def test_browser_compatible_details():
    # Default port dropped, dot segments resolved, spaces percent-encoded, whitespace trimmed.
    assert normalize_url("https://example.com:443/a/./b/../c") == "https://example.com/a/c"
    assert normalize_url("http://example.com:8080/x") == "http://example.com:8080/x"
    assert normalize_url("https://example.com/a b") == "https://example.com/a%20b"
    assert normalize_url("  https://example.com/x  ") == "https://example.com/x"


def test_origin_of():
    assert origin_of("https://example.com/a/b?c=1") == "https://example.com"
    assert origin_of("http://example.com:8080/a") == "http://example.com:8080"


# --- UrlFilter --------------------------------------------------------------------------


def filter_for(**overrides) -> UrlFilter:
    options = {"start_urls": ["https://example.com/help"], **overrides}
    return UrlFilter(**options)


def test_defaults_allowed_hosts_to_the_seeds():
    url_filter = filter_for()
    assert url_filter.allowed_hosts == ["example.com"]
    assert url_filter.is_crawlable("https://example.com/anything")
    assert not url_filter.is_crawlable("https://somewhere-else.test/page")


def test_includes_subdomains_but_not_suffix_lookalikes():
    url_filter = filter_for()
    assert url_filter.is_crawlable("https://help.example.com/returns")
    assert not url_filter.is_crawlable("https://notexample.com/page")
    assert not url_filter.is_crawlable("https://example.com.evil.test/page")


def test_applies_include_patterns():
    url_filter = filter_for(include=[r"^https://example\.com/(help|blog)(/|$)"])
    assert url_filter.is_crawlable("https://example.com/help/returns")
    assert url_filter.is_crawlable("https://example.com/blog")
    assert not url_filter.is_crawlable("https://example.com/products/123")


def test_exclude_beats_include():
    url_filter = filter_for(include=["/help"], exclude=["/help/internal"])
    assert url_filter.is_crawlable("https://example.com/help/returns")
    assert not url_filter.is_crawlable("https://example.com/help/internal/notes")


def test_patterns_match_the_absolute_url():
    url_filter = filter_for(
        allowed_hosts=["example.com"], include=[r"^https://help\.example\.com/"]
    )
    assert url_filter.is_crawlable("https://help.example.com/x")
    assert not url_filter.is_crawlable("https://example.com/x")


def test_explicit_allowed_hosts_win_over_seeds():
    url_filter = filter_for(allowed_hosts=["docs.example.com"])
    assert url_filter.is_crawlable("https://docs.example.com/x")
    assert not url_filter.is_crawlable("https://example.com/help")


def test_seeds_allowed_hosts_from_sitemaps_too():
    url_filter = filter_for(start_urls=[], sitemaps=["https://cdn.example.org/sitemap.xml"])
    assert url_filter.allowed_hosts == ["cdn.example.org"]


def test_rejects_an_unusable_url_rather_than_raising():
    assert not filter_for().is_crawlable("mailto:someone@example.com")


def test_real_profile_excludes():
    # A few of config/site-profile.json's actual patterns.
    url_filter = filter_for(
        allowed_hosts=["acme-learning.example"],
        include=[r"^https://(www\.)?acme-learning\.example/"],
        exclude=["/blog/tag/", r"/page/\d+/?$", r"\.(pdf|zip|docx?)$", r"/feed/?$"],
    )
    assert url_filter.is_crawlable("https://acme-learning.example/services/cloud")
    assert not url_filter.is_crawlable("https://acme-learning.example/blog/tag/ai")
    assert not url_filter.is_crawlable("https://acme-learning.example/blog/page/3")
    assert not url_filter.is_crawlable("https://acme-learning.example/brochure.pdf")
    assert not url_filter.is_crawlable("https://acme-learning.example/feed")


# --- classify_url -----------------------------------------------------------------------


def test_classify_first_matching_rule_wins():
    rules = [
        ClassifyRule(pattern="/casestudy/", content_type="guide"),
        ClassifyRule(pattern="/blog/", content_type="blog"),
        ClassifyRule(pattern="/(privacy|terms)/", content_type="policy"),
    ]
    assert classify_url("https://x.com/casestudy/a", rules, "page") == "guide"
    assert classify_url("https://x.com/blog/casestudy/a", rules, "page") == "guide"
    assert classify_url("https://x.com/privacy/", rules, "page") == "policy"
    assert classify_url("https://x.com/about", rules, "page") == "page"
