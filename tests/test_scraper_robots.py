"""robots.txt parsing (ported from robots.test.js), including wildcards and merging."""

import pytest

from shopsage.scraper.fetching import USER_AGENT
from shopsage.scraper.robots import merge_robots, parse_robots

AGENT = USER_AGENT


@pytest.mark.parametrize("contents", ["", "   ", None])
def test_allows_everything_when_absent_or_empty(contents):
    assert parse_robots(contents, AGENT).is_allowed("/anything")


def test_honours_disallow_for_the_wildcard_group():
    rules = parse_robots("User-agent: *\nDisallow: /admin", AGENT)
    assert not rules.is_allowed("/admin")
    assert not rules.is_allowed("/admin/users")
    assert rules.is_allowed("/help")


def test_empty_disallow_allows_everything():
    assert parse_robots("User-agent: *\nDisallow:", AGENT).is_allowed("/anything")


def test_longest_matching_rule_wins():
    rules = parse_robots("User-agent: *\nDisallow: /admin\nAllow: /admin/help", AGENT)
    assert not rules.is_allowed("/admin/secrets")
    assert rules.is_allowed("/admin/help")
    assert rules.is_allowed("/admin/help/faq")


def test_allow_wins_a_tie():
    assert parse_robots("User-agent: *\nDisallow: /x\nAllow: /x", AGENT).is_allowed("/x")


def test_specific_group_replaces_the_wildcard_group():
    contents = "User-agent: *\nDisallow: /\n\nUser-agent: ShopSageBot\nDisallow: /private"
    rules = parse_robots(contents, AGENT)
    assert rules.is_allowed("/help"), "the wildcard Disallow must not apply to us"
    assert not rules.is_allowed("/private")


def test_consecutive_user_agent_lines_share_rules():
    contents = "User-agent: ShopSageBot\nUser-agent: OtherBot\nDisallow: /shared"
    assert not parse_robots(contents, AGENT).is_allowed("/shared")


def test_star_wildcard():
    rules = parse_robots("User-agent: *\nDisallow: /*.pdf", AGENT)
    assert not rules.is_allowed("/guides/manual.pdf")
    assert rules.is_allowed("/guides/manual.html")


def test_dollar_end_anchor():
    rules = parse_robots("User-agent: *\nDisallow: /help$", AGENT)
    assert not rules.is_allowed("/help")
    assert rules.is_allowed("/help/returns")


def test_wildcard_and_anchor_together():
    rules = parse_robots("User-agent: *\nDisallow: /*.pdf$\nDisallow: /wp-*/", AGENT)
    assert not rules.is_allowed("/files/a.pdf")
    assert rules.is_allowed("/files/a.pdf.html")
    assert not rules.is_allowed("/wp-admin/x")


def test_crawl_delay():
    assert parse_robots("User-agent: *\nCrawl-delay: 2.5", AGENT).crawl_delay_seconds == 2.5
    last = parse_robots("User-agent: *\nCrawl-delay: 1\nCrawl-delay: 5", AGENT)
    assert last.crawl_delay_seconds == 5
    assert parse_robots("User-agent: *\nCrawl-delay: soon", AGENT).crawl_delay_seconds is None


def test_collects_global_sitemaps():
    contents = (
        "Sitemap: https://example.com/sitemap.xml\nUser-agent: *\nDisallow: /admin\n"
        "Sitemap: https://example.com/news.xml"
    )
    assert parse_robots(contents, AGENT).sitemaps == (
        "https://example.com/sitemap.xml",
        "https://example.com/news.xml",
    )


def test_ignores_comments_and_field_case():
    contents = "# a comment\nUSER-AGENT: *\nDISALLOW: /admin # trailing"
    assert not parse_robots(contents, AGENT).is_allowed("/admin")


def test_ignores_directives_before_any_user_agent():
    assert parse_robots("Disallow: /orphan", AGENT).is_allowed("/orphan")


def test_allows_everything_when_no_group_applies():
    assert parse_robots("User-agent: SomeoneElse\nDisallow: /", AGENT).is_allowed("/help")


def test_escapes_regex_metacharacters():
    rules = parse_robots("User-agent: *\nDisallow: /a+b", AGENT)
    assert not rules.is_allowed("/a+b")
    assert rules.is_allowed("/aaab")


def test_merge_is_conservative():
    first = parse_robots("User-agent: *\nDisallow: /a\nCrawl-delay: 1", AGENT)
    second = parse_robots("User-agent: *\nDisallow: /b\nCrawl-delay: 3", AGENT)
    merged = merge_robots([first, second])
    assert not merged.is_allowed("/a")
    assert not merged.is_allowed("/b")
    assert merged.is_allowed("/c")
    assert merged.crawl_delay_seconds == 3
