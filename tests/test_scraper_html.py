"""HTML -> heading-preserving text and metadata (ported from html-document.test.js)."""

import re

from shopsage.scraper.html_document import parse_html_page


def page(body: str, head: str = "") -> str:
    return (
        f'<!doctype html><html lang="en-GB"><head><title>Site</title>{head}</head>'
        f"<body>{body}</body></html>"
    )


# --- Chrome removal ---------------------------------------------------------------------


def test_removes_nav_header_footer_and_aside():
    text = parse_html_page(
        page(
            "<nav>Home Products Basket</nav><header>Store header</header>"
            "<main><p>Unopened items may be returned within thirty days.</p></main>"
            "<aside>Related links</aside><footer>Copyright notice</footer>"
        )
    ).text
    assert "Unopened items" in text
    for chrome in ("Basket", "Store header", "Related links", "Copyright"):
        assert chrome not in text


def test_removes_scripts_styles_and_forms():
    text = parse_html_page(
        page(
            "<main><script>var tracking = 1;</script><style>.a { color: red }</style>"
            '<form><input name="q"></form><p>Real content lives here.</p></main>'
        )
    ).text
    assert "tracking" not in text
    assert "color" not in text
    assert "Real content" in text


def test_removes_elements_hidden_from_assistive_technology():
    text = parse_html_page(
        page('<main><p aria-hidden="true">Decorative</p><p>Substance</p></main>')
    ).text
    assert "Decorative" not in text
    assert "Substance" in text


def test_removes_role_based_chrome():
    text = parse_html_page(
        page('<div role="banner">Banner</div><div role="main"><p>Core text.</p></div>')
    ).text
    assert "Banner" not in text
    assert "Core text." in text


# --- Structure --------------------------------------------------------------------------


def test_preserves_headings_as_markdown_with_level():
    text = parse_html_page(
        page("<main><h1>A</h1><h2>Returns</h2><p>Within 30 days.</p><h3>B</h3></main>")
    ).text
    lines = text.split("\n")
    assert "# A" in lines
    assert "## Returns" in lines
    assert "### B" in lines


def test_heading_with_inline_markup_and_newlines_stays_one_line():
    text = parse_html_page(
        page("<main><h2>\n  Our <em>Cloud</em>\n Services </h2><p>x</p></main>")
    ).text
    assert "## Our Cloud Services" in text.split("\n")


def test_preserves_list_items():
    text = parse_html_page(
        page("<main><ul><li>Unopened</li><li>Within thirty days</li></ul></main>")
    ).text
    assert "- Unopened" in text
    assert "- Within thirty days" in text


def test_keeps_a_sentence_whole_across_inline_markup():
    text = parse_html_page(
        page("<main><p>Return <strong>unopened</strong> items <em>only</em>.</p></main>")
    ).text
    assert "Return unopened items only." in text


def test_separates_paragraphs_with_a_blank_line():
    text = parse_html_page(page("<main><p>First.</p><p>Second.</p></main>")).text
    assert re.search(r"First\.\s*\n\s*\n?\s*Second\.", text)


def test_skips_comments():
    text = parse_html_page(page("<main><!-- ko if: x --><p>Visible.</p><!-- /ko --></main>")).text
    assert "ko if" not in text
    assert "Visible." in text


# --- Content container ------------------------------------------------------------------


def test_prefers_main():
    text = parse_html_page(
        page("<div>Outside</div><main><p>Inside the main element.</p></main>")
    ).text
    assert "Outside" not in text
    assert "Inside the main" in text


def test_falls_back_to_article_then_body():
    assert (
        "Article body" in parse_html_page(page("<article><p>Article body here.</p></article>")).text
    )
    assert "Unstructured" in parse_html_page(page("<p>Unstructured but real content.</p>")).text


# --- Metadata ---------------------------------------------------------------------------


def test_prefers_h1_over_title_then_og_title_then_title():
    assert (
        parse_html_page(page("<main><h1>Returns policy</h1><p>T.</p></main>")).title
        == "Returns policy"
    )
    with_og = page("<main><p>x</p></main>", '<meta property="og:title" content="Social">')
    assert parse_html_page(with_og).title == "Social"
    assert parse_html_page(page("<main><p>x</p></main>")).title == "Site"


def test_reads_canonical_description_and_language():
    parsed = parse_html_page(
        page(
            "<main><p>x</p></main>",
            '<link rel="canonical" href="/help/returns">'
            '<meta name="description" content="  How returns work ">',
        )
    )
    assert parsed.canonical_url == "/help/returns"
    assert parsed.description == "How returns work"
    assert parsed.locale == "en-GB"


def test_detects_noindex_including_googlebot():
    robots = page("<main><p>x</p></main>", '<meta name="robots" content="noindex,follow">')
    googlebot = page("<main><p>x</p></main>", '<meta name="googlebot" content="NOINDEX">')
    assert parse_html_page(robots).noindex
    assert parse_html_page(googlebot).noindex
    assert not parse_html_page(page("<main><p>x</p></main>")).noindex


# --- Links ------------------------------------------------------------------------------


def test_collects_links_including_from_removed_chrome():
    parsed = parse_html_page(
        page(
            '<nav><a href="/help">Help</a></nav><main><a>No target</a><a href="https://x.test/b">B</a></main>'
        )
    )
    assert parsed.links == ["/help", "https://x.test/b"]


def test_survives_malformed_html():
    parse_html_page("<html><body><main><p>Unclosed paragraph<div>Nested oddly</main>")


def test_extracts_content_past_a_noisy_head():
    scripts = "\n".join(f"<script>var x{i} = {i};</script>" for i in range(120))
    html = (
        "<html><head><title>Category</title>"
        '<link rel="canonical" href="https://example.test/categoryhttps://example.test/category"/>'
        f"{scripts}</head><body>"
        "<div><!-- ko if: cookieMessages --><div></div><!-- /ko --></div>"
        "<main><p>Real product listing copy lives here, well past the noisy head.</p></main>"
        "</body></html>"
    )
    assert "Real product listing copy" in parse_html_page(html).text
