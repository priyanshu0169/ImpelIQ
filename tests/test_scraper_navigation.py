"""Navigation extraction and navigation documents (ported from navigation.test.js)."""

import re

from bs4 import BeautifulSoup

from shopsage.documents import create_document
from shopsage.scraper.html_document import parse_html_page
from shopsage.scraper.navigation import (
    build_navigation_documents,
    description_of,
    extract_navigation,
)

# Generic markup - nav, nested ul, footer headings - not a copy of any site's classes.
SITE_HTML = """
<html lang="en"><head><title>Home</title></head><body>
  <header>
    <nav>
      <ul>
        <li><a href="/">Home</a></li>
        <li>
          <a href="/services/">Services</a>
          <ul>
            <li><a href="/services/artificial-intelligence/">AI</a></li>
            <li><a href="/services/cloud-services/">Cloud</a></li>
            <li><a href="/services/data-analytics/">Data &amp; Analytics</a></li>
          </ul>
        </li>
        <li>
          <span>Industries</span>
          <ul>
            <li><a href="/industries/healthcare/">Healthcare &amp; Life Sciences</a></li>
            <li><a href="/industries/publishing/">Publishing</a></li>
          </ul>
        </li>
        <li>
          <a href="#">Platforms</a>
          <ul><li><a href="https://lumik-platform.example/">Lumi'k Platform</a></li></ul>
        </li>
        <li><a href="/careers/">Careers</a></li>
      </ul>
    </nav>
  </header>
  <main><h1>Home</h1><p>Acme Learning builds digital learning and content platforms for global organisations that need them delivered reliably and at scale.</p></main>
  <footer>
    <div>
      <h3>Resources</h3>
      <ul><li><a href="/casestudy/">Case Studies</a></li><li><a href="/webinars/">Webinars</a></li></ul>
    </div>
    <div>
      <h3>Company</h3>
      <ul><li><a href="/contact/">Contact</a></li><li><a href="mailto:hello@acme-learning.example">Email us</a></li></ul>
    </div>
  </footer>
</body></html>"""

BOOTSTRAP_MENU = """
<html><body><header><nav>
  <div class="navbar-nav">
    <div class="nav-item dropdown">
      <a class="nav-link dropdown-toggle" href="/industries/">Industries</a>
      <div class="dropdown-menu">
        <h4>Overview</h4>
        <a href="/industries/healthcare/">Healthcare &amp; Life Sciences</a>
        <a href="/industries/publishing/">Publishing</a>
      </div>
    </div>
    <div class="nav-item dropdown">
      <a class="nav-link dropdown-toggle" href="/services/">Services</a>
      <div class="dropdown-menu">
        <h4>Overview</h4>
        <a href="/services/artificial-intelligence/">AI</a>
        <a href="/services/cloud-services/">Cloud</a>
      </div>
    </div>
  </div>
</nav></header></body></html>"""


def navigation_of(html: str = SITE_HTML):
    return parse_html_page(html).navigation


def find(links, label):
    return next((link for link in links if link.label == label), None)


# --- extract_navigation -----------------------------------------------------------------


def test_reads_primary_menu_links():
    links = navigation_of()
    assert find(links, "Home").region == "primary"
    assert find(links, "Careers").href == "/careers/"


def test_groups_dropdown_children_under_parent_link_label():
    links = navigation_of()
    for label in ("AI", "Cloud", "Data & Analytics"):
        assert find(links, label).group == "Services"


def test_groups_a_dropdown_whose_parent_is_not_a_link():
    links = navigation_of()
    assert find(links, "Healthcare & Life Sciences").group == "Industries"
    assert find(links, "Publishing").group == "Industries"


def test_groups_footer_links_under_their_column_heading():
    links = navigation_of()
    assert find(links, "Case Studies").group == "Resources"
    assert find(links, "Case Studies").region == "footer"
    assert find(links, "Contact").group == "Company"


def test_keeps_external_destinations_and_skips_non_destinations():
    links = navigation_of()
    lumik = find(links, "Lumi'k Platform")
    assert lumik.href == "https://lumik-platform.example/"
    assert lumik.group == "Platforms"
    assert find(links, "Email us") is None
    assert all(link.href != "#" for link in links)


def test_deduplicates_a_menu_repeated_for_desktop_and_mobile():
    header = re.search(r"<header>.*</header>", SITE_HTML, re.DOTALL).group(0)
    doubled = SITE_HTML.replace("</body>", header + "</body>")
    services = [link for link in navigation_of(doubled) if link.group == "Services"]
    assert len(services) == 3


def test_attributes_a_nav_inside_a_footer_to_the_footer():
    soup = BeautifulSoup(
        '<html><body><footer><nav><ul><li><a href="/terms/">Terms</a></li></ul></nav></footer></body></html>',
        "lxml",
    )
    assert find(extract_navigation(soup), "Terms").region == "footer"


def test_sibling_trigger_names_the_section_not_the_panel_heading():
    links = navigation_of(BOOTSTRAP_MENU)
    assert find(links, "Healthcare & Life Sciences").group == "Industries"
    assert find(links, "Cloud").group == "Services"
    groups = {link.group for link in links}
    assert {"Industries", "Services"} <= groups
    assert "Overview" not in groups
    assert find(links, "AI").parent == "Overview"


def test_ignores_an_icon_only_trigger():
    soup = BeautifulSoup(
        '<html><body><nav><div><button aria-haspopup="true"></button><div><a href="/a/">A</a></div></div></nav></body></html>',
        "lxml",
    )
    assert find(extract_navigation(soup), "A").group is None


def test_mega_menu_uses_the_outermost_list_item_as_section():
    html = """<html><body><nav><ul>
      <li><a href="/industries/">Industries</a><ul>
        <li><a href="/industries/">Overview</a><ul>
          <li><a href="/industries/healthcare/">Healthcare</a></li></ul></li></ul></li>
      <li><a href="/services/">Services</a><ul>
        <li><a href="/services/">Overview</a><ul>
          <li><a href="/services/cloud/">Cloud</a></li></ul></li></ul></li>
    </ul></nav></body></html>"""
    links = navigation_of(html)
    assert find(links, "Healthcare").group == "Industries"
    assert find(links, "Healthcare").parent == "Overview"
    assert find(links, "Cloud").group == "Services"


def test_returns_nothing_for_a_page_with_no_chrome():
    assert navigation_of("<html><body><main><p>Bare.</p></main></body></html>") == []


# --- build_navigation_documents ---------------------------------------------------------

PAGE_URL = "https://acme-learning.example/"
CLOUD = "https://acme-learning.example/services/cloud-services"
CLOUD_DESCRIPTION = (
    "Acme Learning cloud services help organisations migrate, modernise and operate their "
    "platforms with security and cost control built in from the start."
)


def build(descriptions=None, page_url=PAGE_URL):
    return build_navigation_documents(
        navigation=navigation_of(),
        page_url=page_url,
        descriptions=descriptions or {},
        site_id="acme-learning",
        source_id="acme-learning-website",
    )


def section(documents, title):
    return next(document for document in documents if document.title == title)


def test_one_document_per_section():
    services = section(build(), "Services")
    assert services.metadata["item_count"] == 3
    assert services.text.startswith("## Services\n")
    for label in ("AI", "Cloud", "Data & Analytics"):
        assert label in services.text


def test_documents_are_navigation_content_with_synthetic_reference_and_no_url():
    for document in build():
        assert document.content_type == "navigation"
        assert re.match(
            r"^https://acme-learning\.example#navigation/(primary|footer)/[a-z0-9-]+$", document.reference
        )
        assert document.url is None
    assert (
        section(build(), "Services").reference == "https://acme-learning.example#navigation/primary/services"
    )


def test_items_carry_resolved_absolute_urls():
    assert f"Link: {CLOUD}" in section(build(), "Services").text


def test_uses_crawled_descriptions_and_never_invents_one():
    without = section(build(), "Services")
    assert without.metadata["described_count"] == 0
    assert "- AI Link: https" in without.text

    described = section(build({CLOUD: CLOUD_DESCRIPTION}), "Services")
    assert "migrate, modernise and operate" in described.text
    assert described.metadata["described_count"] == 1


def test_keeps_descriptions_short_enough_for_a_list():
    long = "Detail about the service. " * 60
    text = section(build({CLOUD: long}), "Services").text
    line = next(row for row in text.split("\n") if "Cloud" in row)
    assert len(line) < 400


def test_content_hash_changes_with_description_but_identity_does_not():
    before = section(build({CLOUD: CLOUD_DESCRIPTION}), "Services")
    after = section(
        build({CLOUD: "A completely rewritten summary of the cloud practice and what it covers."}),
        "Services",
    )
    assert before.content_hash != after.content_hash
    assert before.id == after.id


def test_external_destination_and_footer_sections():
    documents = build()
    assert "lumik-platform.example" in section(documents, "Platforms").text
    titles = {document.title for document in documents}
    assert {"Resources", "Company", "Site navigation"} <= titles


def test_identity_is_the_same_whichever_page_the_menu_was_read_from():
    from_home = sorted(document.reference for document in build())
    from_inner = sorted(
        document.reference for document in build(page_url="https://acme-learning.example/careers/")
    )
    assert from_home == from_inner
    assert len({document.id for document in build()}) == len(build())


# --- description_of ---------------------------------------------------------------------


def make_document(text, **metadata):
    return create_document(
        site_id="s", source_id="src", source_type="website", reference="https://x.test/a",
        title="T", text=text, metadata=metadata,
    )  # fmt: skip


def test_description_prefers_meta_description():
    document = make_document(
        "## Heading\n\nSome body prose that is quite long and would otherwise be chosen instead.",
        description="A deliberate summary written for this page by its author.",
    )
    assert description_of(document) == "A deliberate summary written for this page by its author."


def test_description_falls_back_to_leading_prose():
    document = make_document(
        "## Cloud Services\n\n- A list item that is only a menu remnant\n\n"
        "Cloud services help organisations modernise their platforms and operate them reliably."
    )
    assert description_of(document) == (
        "Cloud services help organisations modernise their platforms and operate them reliably."
    )


def test_description_none_without_prose():
    assert description_of(make_document("## Only a heading")) is None
