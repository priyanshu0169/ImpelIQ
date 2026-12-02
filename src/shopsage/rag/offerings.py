"""
Offerings: the company's products and platforms, as its own pages describe them.

Answers about products went wrong in three ways (evaluation, November 2026): a product's
definition lost its place to the page's other excerpts (AIvia: "a governance framework"),
an earlier product name was presented as a current product (ALC Scholar, which the site
itself calls "Now lumi’k"), and menu entries without a description got invented ones.
The site profile therefore holds a curated inventory (`content.offerings`): every name,
kind, status and link in it is an exact quotation from the indexed content, checked by
`shopsage check-offerings`.

    question ─► detect_offerings() ── None ──► ordinary retrieval and context, untouched
                    │ the offerings it names, and whether it asks what the company offers
                    ▼
    with_defining_excerpts()  a named offering's defining excerpt is in the context, within
                              the per-page cap (it replaces that page's lowest excerpt)
    with_offering_mentions()  recency questions instead ("the latest on lumi'k"): each page's
                              one excerpt is a chunk of that page that mentions the offering
                    ▼
    offering_note()     one evidence-backed line per offering named in the question or in
                        the excerpts: what the source calls it, its status, its successor,
                        its link - and every current offering when the question asks for them
    mark_undescribed()  a menu entry without a description says so
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from urllib.parse import urlparse

from shopsage.documents import derive_document_id
from shopsage.rag.models import RetrievedChunk
from shopsage.rag.recency import as_excerpt_of
from shopsage.site_profile import Offering, OfferingEvidence, Offerings, SiteProfile
from shopsage.vector_store import KnowledgeStore

# Marks a defining excerpt that was looked up rather than found by a search query.
DEFINING_QUERY = "(offering definition)"
# A rendered menu line: "- Label Link: url", or "- Label - description Link: url".
_MENU_ITEM = re.compile(r"^(?P<head>- )(?P<label>.+?)(?P<tail> Link: \S+)$", re.MULTILINE)
# Teaser blocks ("Recent News", "Related Blogs") list *other* pages: a name in one says
# nothing about the page it sits on. As a heading inside a chunk, or in its heading trail.
_TEASER = re.compile(r"(?:recent|related)\b", re.IGNORECASE)
_TEASER_HEADING = re.compile(r"^#{1,6}\s+(?:recent|related)\b", re.IGNORECASE | re.MULTILINE)


def fold(text: str) -> str:
    """Lower case, with ’ and ` read as ': "Lumi’k" and "lumi`k" are both "lumi'k"."""
    return text.replace("’", "'").replace("`", "'").lower()


def squash(text: str) -> str:
    """Whitespace collapsed, so a quotation survives re-wrapped lines."""
    return " ".join(text.split())


def contains_quote(text: str, quote: str) -> bool:
    return squash(quote) in squash(text)


def site_host(profile: SiteProfile) -> str:
    """The company's own host ("acme-learning.example"): a link anywhere else is another website."""
    for source in profile.content.sources:
        if source.allowed_hosts:
            return source.allowed_hosts[0]
        for url in source.start_urls:
            if host := urlparse(url).hostname:
                return host.removeprefix("www.")
    return profile.identity.company_name


# --- Which offerings a text names -----------------------------------------------------------


def mentioned(text: str, items: Sequence[Offering]) -> list[Offering]:
    """
    The offerings a text names, in order of first mention. The longest name wins, so
    "lumi'k AI Hub" is that offering and not also "lumi'k".
    """
    by_name = {fold(name): item for item in items for name in item.names}
    if not by_name or not text:
        return []
    alternatives = "|".join(re.escape(name) for name in sorted(by_name, key=len, reverse=True))
    found: dict[str, Offering] = {}
    for match in re.finditer(rf"(?<!\w)(?:{alternatives})(?!\w)", fold(text)):
        item = by_name[match.group(0)]
        found.setdefault(item.id, item)
    return list(found.values())


@dataclass
class OfferingContext:
    """Set only when a question names an offering or asks what the company offers."""

    items: Sequence[Offering]  # the whole inventory
    named: list[Offering] = field(default_factory=list)  # named in the question
    listing: bool = False  # "what products and platforms ...?"
    host: str = ""  # the company's own host


def detect_offerings(question: str, offerings: Offerings, host: str) -> OfferingContext | None:
    named = mentioned(question, offerings.items)
    listing = offerings.asked_about_in(question)
    if not named and not listing:
        return None
    return OfferingContext(items=offerings.items, named=named, listing=listing, host=host)


# --- What the answering model is told -------------------------------------------------------


def offering_note(context: OfferingContext, chunks: Iterable[RetrievedChunk]) -> str:
    """
    One line per offering named in the question or in the excerpts - and, when the
    question asks what the company offers, per current offering - with what the source
    calls it, its status and successor, its link, and its defining quotation.
    """
    shown: list[Offering] = list(context.named)
    if context.listing:
        shown += [item for item in context.items if item.status == "current"]
    for chunk in chunks:
        shown += mentioned(f"{chunk.label}\n{chunk.text}", context.items)
    unique = list({item.id: item for item in shown}.values())  # first mention keeps its place
    if not unique:
        return ""
    lines = [
        "Offerings, as the company's own pages describe them. Describe an offering no "
        "further than these lines and the excerpts support; never invent a description."
    ]
    if context.listing:
        lines.append(
            "Asked what the company offers: name every current offering below, each with "
            "the description given here."
        )
    lines += [status_line(item, context.host) for item in unique]
    return "\n".join(lines)


def status_line(item: Offering, host: str) -> str:
    evidence = item.evidence[0]
    line = f"- {item.name} ({item.kind}): {_status(item)}"
    line += f' The site says: "{squash(evidence.quote)}" ({_where(evidence, host)}).'
    if any(e.from_menu for e in item.evidence):
        line += f" It is listed in the {host} menu."
    if item.link:
        link_host = (urlparse(item.link).hostname or "").removeprefix("www.")
        if link_host and link_host != host:
            line += f" Its link, {item.link}, is on {link_host}, a separate website, not a page on {host}."
        else:
            line += f" Its page: {item.link}."
    if item.limited_description:
        line += f" {host} says little more about it: say so rather than add detail."
    return line


def _status(item: Offering) -> str:
    if item.status == "current":
        return "current."
    if item.status == "historical" and item.successor:
        return (
            f"historical - the site gives it as an earlier name of {item.successor}. Do not "
            f"present it as a separate current offering. The site does not say whether all "
            f"of its features continue in {item.successor}."
        )
    if item.status == "historical":
        return "historical, as the site itself says. Do not present it as a current offering."
    return "its current status is not stated on the site: do not call it current or discontinued."


def _where(evidence: OfferingEvidence, host: str) -> str:
    return f"the {host} menu" if evidence.from_menu else evidence.source


def mark_undescribed(text: str, host: str) -> str:
    """Menu entries without a description say so, instead of inviting an invented one."""

    def mark(match: re.Match[str]) -> str:
        if " - " in match.group("label"):  # "- Label - description Link: url"
            return match.group(0)
        return (
            f"{match.group('head')}{match.group('label')} "
            f"(No description available on {host}.){match.group('tail')}"
        )

    return _MENU_ITEM.sub(mark, text)


# --- Defining excerpts ----------------------------------------------------------------------


def evidence_document_ids(
    evidence: OfferingEvidence, site_id: str, source_ids: Iterable[str]
) -> list[str]:
    """The stored document a quotation is in: ids derive from the document's reference."""
    return [derive_document_id(site_id, source_id, evidence.source) for source_id in source_ids]


async def defining_excerpt(
    store: KnowledgeStore, site_id: str, source_ids: Sequence[str], item: Offering
) -> RetrievedChunk | None:
    """The first stored chunk holding the offering's first quotation; None if it is gone."""
    evidence = item.evidence[0]
    found: list[tuple[int, RetrievedChunk]] = []
    async for point in store.scroll_points(
        store.site_filter(
            site_id, document_id=evidence_document_ids(evidence, site_id, source_ids)
        ),
        payload=True,
    ):
        payload = point.payload or {}
        if contains_quote(str(payload.get("text", "")), evidence.quote):
            chunk = RetrievedChunk.from_payload(str(point.id), 0.0, payload, DEFINING_QUERY)
            found.append((int(payload.get("chunk_index", 0)), chunk))
    return min(found, key=lambda pair: pair[0])[1] if found else None


def own_text(chunk: RetrievedChunk, text: str | None = None) -> str:
    """
    The chunk's own words (of `text`, by default all of it): none of a teaser block's, and
    nothing when the chunk lies inside one.
    """
    text = chunk.text if text is None else text
    if any(_TEASER.match(part.strip()) for part in chunk.heading_path.split(" > ")):
        return ""
    cut = _TEASER_HEADING.search(text)
    return text[: cut.start()] if cut else text


def mentions(
    chunk: RetrievedChunk,
    items: Sequence[Offering],
    shown: Callable[[str], str] | None = None,
) -> bool:
    """
    Does the excerpt itself - its page title or its own words - name one of `items`?
    `shown` cuts the text to what the answering model sees: a mention past the cut does
    not count (the ISO certificate names lumi'k only at character 1,975 of 2,369).
    """
    text = shown(chunk.text) if shown is not None else chunk.text
    return bool(mentioned(f"{chunk.title}\n{own_text(chunk, text)}", items))


async def with_offering_mentions(
    store: KnowledgeStore,
    site_id: str,
    chunks: list[RetrievedChunk],
    named: Sequence[Offering],
    shown: Callable[[str], str] | None = None,
) -> list[RetrievedChunk]:
    """
    For a recency question that names an offering ("the latest on lumi'k"): each page is
    shown by one excerpt, and an excerpt that never names the offering hides why the page
    is relevant. Observed live: the ORA launch's first chunk does not mention lumi'k; its
    second says "ORA operates as the orchestration layer of lumi’k Fabric".

    Such an excerpt is replaced by the first chunk of the same page whose own words name
    the offering within what the model is shown (`shown`; teaser blocks about other pages
    do not count). Only the excerpt changes: the order, one excerpt per page, and each
    item's title, URL, dates and scores stay. A page that never names it visibly keeps
    its excerpt.
    """
    lacking = {chunk.document_id for chunk in chunks if not mentions(chunk, named, shown)}
    if not named or not lacking:
        return chunks
    first: dict[str, tuple[int, RetrievedChunk]] = {}
    async for point in store.scroll_points(
        store.site_filter(site_id, document_id=sorted(lacking)), payload=True
    ):
        payload = point.payload or {}
        candidate = RetrievedChunk.from_payload(str(point.id), 0.0, payload, DEFINING_QUERY)
        index = int(payload.get("chunk_index", 0))
        known = first.get(candidate.document_id)
        if mentions(candidate, named, shown) and (known is None or index < known[0]):
            first[candidate.document_id] = (index, candidate)
    return [
        as_excerpt_of(chunk, first[chunk.document_id][1])
        if chunk.document_id in first and not mentions(chunk, named, shown)
        else chunk
        for chunk in chunks
    ]


def source_of(chunk: RetrievedChunk) -> str:
    """The page a chunk belongs to, as the per-page cap counts it (see context.diversify)."""
    return chunk.url or chunk.title or chunk.id


def with_defining_excerpts(
    chunks: list[RetrievedChunk],
    defining: Sequence[RetrievedChunk],
    *,
    max_per_source: int,
    top_k: int,
    scored: dict[str, RetrievedChunk] | None = None,
) -> list[RetrievedChunk]:
    """
    Make sure each defining excerpt is among the final chunks, without breaking the
    per-page cap or the total: on a page already at its cap (or a full list), it replaces
    that page's lowest-ranked excerpt; otherwise it joins the page's excerpts, or leads
    the list when its page has none. A chunk the reranker saw keeps its score.
    """
    result = list(chunks)
    kept: set[str] = set()
    for excerpt in defining:
        if any(chunk.id == excerpt.id for chunk in result):
            kept.add(excerpt.id)
            continue
        excerpt = (scored or {}).get(excerpt.id, excerpt)
        page = [i for i, chunk in enumerate(result) if source_of(chunk) == source_of(excerpt)]
        replaceable = [i for i in page if result[i].id not in kept]
        if page and (len(page) >= max_per_source or len(result) >= top_k):
            if not replaceable:
                continue
            result[replaceable[-1]] = excerpt
        elif page:
            result.insert(page[-1] + 1, excerpt)
        else:
            others = [i for i, chunk in enumerate(result) if chunk.id not in kept]
            if len(result) >= top_k:
                if not others:
                    continue
                result.pop(others[-1])
            result.insert(0, excerpt)
        kept.add(excerpt.id)
    return result


# --- Checking the inventory against the knowledge base --------------------------------------


@dataclass
class OfferingCheck:
    item: Offering
    problems: list[str] = field(default_factory=list)
    defining: RetrievedChunk | None = None  # where the first quotation was found


def check_offerings(
    offerings: Offerings,
    chunks: Sequence[RetrievedChunk],
    site_id: str,
    source_ids: Sequence[str],
) -> list[OfferingCheck]:
    """
    Every quotation must be in a stored chunk of its document, and the kind, successor,
    link and a name must each occur in a quotation: nothing in the inventory is unsourced.
    """
    by_document: dict[str, list[RetrievedChunk]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk.document_id, []).append(chunk)
    checks = []
    for item in offerings.items:
        check = OfferingCheck(item=item)
        for number, evidence in enumerate(item.evidence, 1):
            stored = [
                chunk
                for document_id in evidence_document_ids(evidence, site_id, source_ids)
                for chunk in by_document.get(document_id, [])
            ]
            holding = [chunk for chunk in stored if contains_quote(chunk.text, evidence.quote)]
            if not stored:
                check.problems.append(
                    f"quote {number}: {evidence.source} is not in the knowledge base"
                )
            elif not holding:
                check.problems.append(f"quote {number}: not found in {evidence.source}")
            elif number == 1:
                check.defining = holding[0]
        quotes = [fold(squash(evidence.quote)) for evidence in item.evidence]
        for label, value in (
            ("kind", item.kind),
            ("successor", item.successor),
            ("link", item.link),
        ):
            if value and not any(fold(value) in quote for quote in quotes):
                check.problems.append(f"{label} {value!r} does not occur in any quote")
        if not any(fold(name) in quote for name in item.names for quote in quotes):
            check.problems.append("no quote names the offering")
        checks.append(check)
    return checks
