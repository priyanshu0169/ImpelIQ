"""Canonical URLs cannot reassign document identity (ported from canonical-safety.test.js)."""

from shopsage.scraper.html_document import ParsedPage
from shopsage.scraper.page_document import page_to_document, truncate
from shopsage.site_profile import ClassifyRule

PROSE = (
    "Enough prose to clear the minimum-length floor that keeps redirect stubs and "
    "JavaScript shells out of the corpus entirely."
)


def convert(url, **overrides):
    fields = {"title": "A page", "text": PROSE, "locale": "en", **overrides}
    return page_to_document(
        ParsedPage(**fields), url=url, site_id="acme-learning", source_id="acme-learning-website"
    )


def test_refuses_a_canonical_naming_a_sibling_page():
    # The regression this suite exists for: one leader's biography stored under another's URL.
    fetched = "https://acme-learning.example/about-us/leadership/jane-doe"
    document = convert(
        fetched,
        title="Jane Doe",
        canonical_url="https://acme-learning.example/about-us/leadership/john-smith/",
    )
    assert document.url == fetched
    assert document.title == "Jane Doe"


def test_two_cross_declaring_siblings_stay_distinct():
    jane = convert(
        "https://acme-learning.example/about-us/leadership/jane-doe",
        canonical_url="https://acme-learning.example/about-us/leadership/john-smith/",
    )
    john = convert(
        "https://acme-learning.example/about-us/leadership/john-smith",
        title="John Smith",
        canonical_url="https://acme-learning.example/about-us/leadership/john-smith/",
    )
    assert jane.id != john.id
    assert john.url == "https://acme-learning.example/about-us/leadership/john-smith"


def test_refuses_deeper_unrelated_and_root_canonicals():
    cases = [
        ("https://acme-learning.example/whitepaper", "https://acme-learning.example/blog/whitepaper/"),
        (
            "https://acme-learning.example/white-papers",
            "https://acme-learning.example/whitepaper/multi-cloud-finops-adoption/",
        ),
        ("https://acme-learning.example/services/cloud-services", "https://acme-learning.example/"),
    ]
    for fetched, canonical in cases:
        assert convert(fetched, canonical_url=canonical).url == fetched


def test_accepts_canonicals_that_only_simplify_the_path():
    accepted = [
        (
            "https://example.com/category/shoes/help/returns?page=2",
            "https://example.com/help/returns",
        ),
        ("https://example.com/help/returns?session=abc", "https://example.com/help/returns"),
        ("https://example.com/help/returns/page/2", "https://example.com/help/returns"),
        ("https://example.com/help/returns", "/help/returns/"),  # relative canonical
    ]
    for fetched, canonical in accepted:
        document = convert(fetched, canonical_url=canonical)
        assert document.url == "https://example.com/help/returns"
        assert document.reference == document.url
        assert "canonical_mismatch" not in document.metadata


def test_records_fetched_url_when_canonical_was_adopted():
    fetched = "https://example.com/category/shoes/help/returns?page=2"
    document = convert(fetched, canonical_url="https://example.com/help/returns")
    assert document.metadata["fetched_url"] == fetched


def test_flags_a_refused_canonical():
    document = convert(
        "https://acme-learning.example/blog/the-learning-lab",
        canonical_url="https://acme-learning.example/blog/some-other-post/",
    )
    assert document.metadata["canonical_mismatch"] is True
    assert (
        document.metadata["declared_canonical_url"] == "https://acme-learning.example/blog/some-other-post"
    )


def test_flags_foreign_host_and_corrupt_canonicals():
    foreign = convert(
        "https://acme-learning.example/about-us", canonical_url="https://lumik-platform.example/about/"
    )
    assert foreign.url == "https://acme-learning.example/about-us"
    assert foreign.metadata["canonical_mismatch"] is True

    # A templating bug that doubles the origin parses as host "example.comhttps".
    corrupt = convert(
        "https://example.com/caviar", canonical_url="https://example.comhttps://example.com/caviar"
    )
    assert corrupt.url == "https://example.com/caviar"
    assert "fetched_url" not in corrupt.metadata


def test_records_nothing_without_a_canonical():
    document = convert("https://example.com/plain")
    assert "canonical_mismatch" not in document.metadata
    assert "fetched_url" not in document.metadata


def test_skips_noindex_and_thin_pages():
    assert convert("https://example.com/a", noindex=True) is None
    assert convert("https://example.com/a", text="Hi.") is None


def test_classifies_and_keeps_scalar_metadata():
    document = page_to_document(
        ParsedPage(title="Post", text="## Intro\n\n" + PROSE, description="About the post"),
        url="https://example.com/blog/post",
        site_id="s",
        source_id="src",
        classify=[ClassifyRule(pattern="/blog/", content_type="blog")],
        last_modified="Tue, 01 Oct 2024 00:00:00 GMT",
        depth=2,
    )
    assert document.content_type == "blog"
    assert document.text.startswith("## Intro")
    assert document.metadata == {
        "description": "About the post",
        "last_modified": "Tue, 01 Oct 2024 00:00:00 GMT",
        "depth": 2,
        # The HTTP Last-Modified header is not a publication date.
        "published_date_status": "missing",
    }


def test_truncates_at_a_paragraph_boundary():
    text = "a" * 300 + "\n\n" + "b" * 300
    assert truncate(text, 400) == "a" * 300
    assert truncate("x" * 500, 400) == "x" * 400  # no break: hard cut
    assert truncate("short", 400) == "short"
