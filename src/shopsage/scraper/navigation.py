"""
Site navigation: read a site's menus once, and turn them into "what we offer" documents.

Why this exists: the full, current list of a site's services or industries is
almost never on one crawlable page. The hub page for a set is often a
JavaScript-rendered grid (a few dozen characters of extractable text). The complete
list *is* in the navigation, on every page - and `html_document.py` strips `nav`,
`header` and `footer` from every page's text, correctly, because repeating a
hundred menu links into a hundred documents would swamp retrieval.

So the same markup is worthless a hundred times over and valuable exactly once. We
read it once, structurally, and build one document per menu section.

Nothing here names a menu, a section or a URL. Grouping is inferred from the ways
HTML actually expresses it - a list nested in a list item, a trigger next to its
dropdown panel, a heading above a list - so a site that renames "Services" to
"Capabilities" is followed by the next crawl without a code change.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from bs4 import BeautifulSoup, Tag

from shopsage.documents import Document, create_document
from shopsage.scraper.urls import normalize_url, origin_of

Region = Literal["primary", "footer"]

# Long enough for a real menu label, short enough to reject a paragraph swept up by accident.
MAX_LABEL_LENGTH = 120

# Hrefs that are not destinations: in-page jumps, mail, phone, scripted handlers.
_NON_DESTINATION_HREF = re.compile(r"^(#|mailto:|tel:|javascript:|data:|sms:)", re.IGNORECASE)
_HEADING = re.compile(r"^h[1-6]$")

# A description long enough to help in a list, short enough not to be the page itself.
MAX_DESCRIPTION_LENGTH = 240
# Below this a "description" is a fragment, and no description reads better than a fragment.
MIN_DESCRIPTION_LENGTH = 40
# Sections with fewer links than this are page furniture, not an offering.
MIN_SECTION_LINKS = 1
# Names for the catch-all sections, used only when the markup declares no grouping.
_UNGROUPED: dict[str, str] = {"primary": "Site navigation", "footer": "Footer links"}


@dataclass(frozen=True)
class NavigationLink:
    region: Region  # where in the page chrome it was found
    label: str  # the visible link text
    href: str  # raw href, unresolved - resolved later against the page URL
    group: str | None = None  # the dropdown / footer-column it sits under
    parent: str | None = None  # a finer sub-group inside that section (menus nested twice)


# =========================================================================================
# Extraction (must run BEFORE the chrome-stripping pass in html_document.py)
# =========================================================================================


def extract_navigation(soup: BeautifulSoup | Tag) -> list[NavigationLink]:
    """Extract navigation links, grouped, from a parsed page."""
    footers = soup.select("footer")

    # A `nav` inside a `footer` is footer navigation. Both selectors would claim it;
    # attributing it to the footer matches what a reader sees, and keeps "what is in
    # the main menu" from silently including the footer's legal links.
    primary = [
        element
        for element in soup.select("header, nav")
        if not any(_contains(footer, element) for footer in footers)
    ]

    return _dedupe([*_collect_region(primary, "primary"), *_collect_region(footers, "footer")])


def _collect_region(roots: Sequence[Tag], region: Region) -> list[NavigationLink]:
    links: list[NavigationLink] = []
    for root in roots:
        for anchor in root.select("a[href]"):
            href = str(anchor.get("href") or "").strip()
            if not href or _NON_DESTINATION_HREF.match(href):
                continue
            label = _text_of(anchor)
            if not label or len(label) > MAX_LABEL_LENGTH:
                continue
            group, parent = _group_label_for(anchor, root)
            links.append(NavigationLink(region, label, href, group, parent))
    return links


def _group_label_for(anchor: Tag, root: Tag) -> tuple[str | None, str | None]:
    """
    Infer which menu section a link belongs to, and which sub-group inside it.

    1. A list nested inside a list item is how most dropdowns are built; the item's
       own label names it. The section is the **outermost** such item, not the
       nearest: a mega-menu whose columns each start with an "Overview" item would
       otherwise name every section "Overview" and merge industries and services into
       one list. The nearest is kept as `parent`.
    2. Otherwise, a trigger next to the panel (Bootstrap-style dropdowns).
    3. Otherwise, a heading above the list (footer columns).
    Nothing found = a genuinely top-level link; no section name is invented.
    """
    enclosing = _enclosing_menu_labels(anchor, root)
    if enclosing:
        outermost, nearest = enclosing[-1], enclosing[0]
        return outermost, (None if nearest == outermost else nearest)

    trigger = _trigger_before(anchor, root)
    heading = _heading_above(anchor, root)

    # A trigger beats a heading found inside the panel: panels that each open with an
    # "<h4>Overview</h4>" must still be named after the control the reader clicked.
    if trigger is not None:
        return trigger, (None if heading is None or heading == trigger else heading)
    return heading, None


def _trigger_before(anchor: Tag, root: Tag) -> str | None:
    """
    The label of the control that opens the panel this link sits in.

    The trigger and the panel are *siblings*, not ancestor and descendant:

        <div class="dropdown">
          <a class="dropdown-toggle">Industries</a>   <- trigger
          <div class="dropdown-menu"> links </div>    <- panel
        </div>

    Matching the relationship rather than class names keeps this generic. The nearest
    qualifying ancestor wins; an empty (icon-only) or over-long sibling is skipped.
    """
    node = anchor.parent
    while node is not None and node is not root:
        previous = _previous_element(node)
        if previous is not None and _opens_something(previous):
            label = _text_of(previous)
            if label and len(label) <= MAX_LABEL_LENGTH:
                return label
        node = node.parent
    return None


def _opens_something(element: Tag) -> bool:
    return (
        element.name in ("a", "button")
        or element.get("role") == "button"
        or element.has_attr("aria-haspopup")
    )


def _enclosing_menu_labels(anchor: Tag, root: Tag) -> list[str]:
    """Labels of every list item that owns a list containing this anchor, nearest first."""
    labels: list[str] = []
    node = anchor.parent
    while node is not None and node is not root:
        if node.name == "li":
            nested = node.select_one("ul, ol")
            if nested is not None and _contains(nested, anchor):
                own = _label_outside(node, nested)
                if own is not None:
                    labels.append(own)
        node = node.parent
    return labels


def _label_outside(item: Tag, nested: Tag) -> str | None:
    """The list item's own label - the part that does not belong to its nested list."""
    for anchor in item.select("a[href]"):
        if _contains(nested, anchor):
            continue
        label = _text_of(anchor)
        if label and len(label) <= MAX_LABEL_LENGTH:
            return label

    # A dropdown whose parent is a button or plain text rather than a link: the item's
    # text minus the nested list's text is what a reader sees as the column title.
    whole, inner = _text_of(item), _text_of(nested)
    own = whole[len(inner) :] if whole.startswith(inner) else whole.replace(inner, "", 1)
    own = own.strip()
    return own if own and len(own) <= MAX_LABEL_LENGTH else None


def _heading_above(anchor: Tag, root: Tag) -> str | None:
    """
    Nearest heading preceding this link, walking outwards.

    Starts at the anchor itself, so a heading directly above a run of links in the
    same container is found - that is how footer columns label their links.
    """
    node: Tag | None = anchor
    while node is not None and node is not root:
        for sibling in node.previous_siblings:
            if isinstance(sibling, Tag) and _HEADING.match(sibling.name or ""):
                label = _text_of(sibling)
                if label and len(label) <= MAX_LABEL_LENGTH:
                    return label
        node = node.parent
    return None


def _dedupe(links: list[NavigationLink]) -> list[NavigationLink]:
    """
    One entry per region + group + parent + href + label.

    The same link legitimately appears twice in one page's chrome - a desktop menu and a
    mobile menu are two copies - and a service listed twice would read as two offerings.
    """
    unique: dict[tuple, NavigationLink] = {}
    for link in links:
        key = (link.region, link.group or "", link.parent or "", link.href, link.label)
        unique.setdefault(key, link)
    return list(unique.values())


def _previous_element(node: Tag) -> Tag | None:
    """The previous sibling that is an element (text and comments are skipped)."""
    for sibling in node.previous_siblings:
        if isinstance(sibling, Tag):
            return sibling
    return None


def _contains(ancestor: Tag, node: Tag) -> bool:
    """DOM `contains`: true for the node itself and for any of its descendants."""
    return node is ancestor or any(parent is ancestor for parent in node.parents)


def _text_of(element: Tag) -> str:
    return re.sub(r"\s+", " ", element.get_text()).strip()


# =========================================================================================
# Documents
# =========================================================================================


@dataclass
class _Section:
    region: Region
    name: str
    items: list[_Item] = field(default_factory=list)


@dataclass(frozen=True)
class _Item:
    label: str
    url: str
    external: bool


def build_navigation_documents(
    *,
    navigation: Sequence[NavigationLink],
    page_url: str,
    descriptions: Mapping[str, str],
    site_id: str,
    source_id: str,
) -> list[Document]:
    """
    One document per menu section - not one per link, and that is the key decision.

    "What services do you offer?" wants the current *set*. A set split across nine
    documents cannot be retrieved as a set: per-source and citation limits would return
    three of the nine and the answer would silently omit six services. One section =
    one document = one chunk, so the list arrives whole.

    Descriptions come from the crawled page each link points at, never from here. A link
    whose target was not crawled is listed with its name and URL only - inventing a
    plausible description of a service a company does not offer would be the most
    damaging thing this module could do.
    """
    documents: list[Document] = []
    for section in _group_into_sections(navigation, page_url):
        if len(section.items) < MIN_SECTION_LINKS:
            continue
        described = [(item, _describe(item.url, descriptions)) for item in section.items]
        documents.append(
            create_document(
                site_id=site_id,
                source_id=source_id,
                source_type="website",
                content_type="navigation",
                # A synthetic reference, deliberately not a real page URL. The document id
                # is derived from it, so a navigation document can never collide with -
                # and overwrite - a page one of its links points at.
                reference=_navigation_reference(page_url, section),
                # No `url`: there is no single page to send a customer to for "the list of
                # services". Each item carries its own link in the text instead.
                title=section.name,
                text=_render_section(section.name, described),
                metadata={
                    "navigation_region": section.region,
                    "navigation_section": section.name,
                    "item_count": len(described),
                    "described_count": sum(1 for _, text in described if text is not None),
                    # Provenance for logs and evaluation; never shown to a customer.
                    "derived_from": "navigation",
                },
            )
        )
    return documents


def description_of(document: Document) -> str | None:
    """
    The best available short description of a crawled page.

    Prefers the page's own meta description, which was written to summarise it. Falls
    back to the leading prose, skipping heading lines (they repeat the title) and list
    items (usually menu remnants).
    """
    declared = document.metadata.get("description")
    if isinstance(declared, str) and len(declared.strip()) >= MIN_DESCRIPTION_LENGTH:
        return declared.strip()

    for block in document.text.split("\n\n"):
        prose = " ".join(
            line for line in block.split("\n") if not line.startswith(("#", "- "))
        ).strip()
        if len(prose) >= MIN_DESCRIPTION_LENGTH:
            return prose
    return None


def _group_into_sections(navigation: Sequence[NavigationLink], page_url: str) -> list[_Section]:
    """Collapse links into named sections, resolving each href against its page."""
    page_host = urlsplit(page_url).hostname
    sections: dict[str, _Section] = {}

    for link in navigation:
        url = normalize_url(link.href, page_url)
        if url is None:
            continue
        name = link.group if link.group is not None else _UNGROUPED[link.region]
        section = sections.setdefault(f"{link.region}|{name}", _Section(link.region, name))

        # An external link is kept: a company's own platform on another domain is still
        # one of its offerings. This does not widen the crawl - nothing here fetches.
        external = urlsplit(url).hostname != page_host
        if not any(item.url == url for item in section.items):
            section.items.append(_Item(link.label, url, external))

    return list(sections.values())


def _navigation_reference(page_url: str, section: _Section) -> str:
    """
    A stable identity for one section: `{origin}#navigation/{region}/{slug}`.

    Keyed on the site origin, not the page the menu was read from, so the identity does
    not change when a later crawl happens to read the menu from a different page.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", section.name.lower()).strip("-")
    return f"{origin_of(page_url)}#navigation/{section.region}/{slug}"


def _render_section(name: str, items: list[tuple[_Item, str | None]]) -> str:
    """`## Section` then `- Label - description Link: url` lines, like page text."""
    lines = []
    for item, description in items:
        suffix = f" - {description}" if description is not None else ""
        lines.append(f"- {item.label}{suffix} Link: {item.url}")
    return f"## {name}\n\n" + "\n".join(lines) + "\n"


def _describe(url: str, descriptions: Mapping[str, str]) -> str | None:
    found = descriptions.get(url)
    if found is None and url.endswith("/"):
        found = descriptions.get(url[:-1])
    if found is None:
        return None
    clipped = _clip(found)
    return None if len(clipped) < MIN_DESCRIPTION_LENGTH else clipped


def _clip(text: str) -> str:
    """Cut to length at a sentence boundary, falling back to a word boundary."""
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= MAX_DESCRIPTION_LENGTH:
        return flat

    window = flat[:MAX_DESCRIPTION_LENGTH]
    sentence_end = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if sentence_end > MAX_DESCRIPTION_LENGTH / 2:
        return window[: sentence_end + 1]

    word_end = window.rfind(" ")
    return (window[:word_end] if word_end > 0 else window) + "..."
