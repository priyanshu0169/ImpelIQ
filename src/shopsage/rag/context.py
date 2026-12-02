"""
Turning retrieved chunks into something a model can read and a customer can check.

* diversify()     - stop five chunks from one page posing as five agreeing sources
* build_context() - numbered excerpts within a character budget
* to_sources()    - the citation list, built from the very chunks that were used
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from shopsage.rag.models import RetrievedChunk, Source
from shopsage.rag.offerings import OfferingContext, mark_undescribed, offering_note
from shopsage.rag.recency import RecencyContext, describe_item, recency_note
from shopsage.site_profile import ContentSection

# Prices in indexed pages may be years old. A stale price stated confidently is the
# most damaging answer an assistant can give, so prices never reach the model.
_PRICE = re.compile(r"(?:\bfrom\s+)?\$\s?\d[\d,]*(?:\.\d{2})?", re.IGNORECASE)
# Per excerpt, for recency questions: the introductions of all top-k items fit the budget.
RECENCY_EXCERPT_CHARACTERS = 1000


def diversify(
    chunks: list[RetrievedChunk],
    max_per_source: int,
    dropped: list[tuple[RetrievedChunk, str]] | None = None,
) -> list[RetrievedChunk]:
    """
    Drop exact duplicates and cap how many chunks any one page contributes.
    `dropped`, when given (retrieval tracing), receives each dropped chunk and the rule.
    """
    seen_text: set[str] = set()
    per_source: dict[str, int] = {}
    kept: list[RetrievedChunk] = []
    for chunk in chunks:  # already sorted best-first
        fingerprint = chunk.text.strip()
        source = chunk.url or chunk.title or chunk.id
        if fingerprint in seen_text or per_source.get(source, 0) >= max_per_source:
            if dropped is not None:
                reason = (
                    "same text as a higher-ranked chunk"
                    if fingerprint in seen_text
                    else f"page already has maxPerSource={max_per_source} higher-ranked chunk(s)"
                )
                dropped.append((chunk, reason))
            continue
        seen_text.add(fingerprint)
        per_source[source] = per_source.get(source, 0) + 1
        kept.append(chunk)
    return kept


def build_context(
    chunks: list[RetrievedChunk],
    max_characters: int,
    recency: RecencyContext | None = None,
    sections: Sequence[ContentSection] = (),
    offerings: OfferingContext | None = None,
) -> tuple[str, list[RetrievedChunk]]:
    """
    Number the excerpts ([1], [2] ...) and stop at the budget - at a chunk boundary,
    never mid-sentence. The best chunk is always included, even if it alone is over
    budget: dropping the best answer to save space would defeat the purpose.

    Dated content (news, blog posts, events ...) carries its labelled dates, so the model
    can tell a 2017 article from last week's and a publication date from a session date.
    For a recency question a date legend comes first, every excerpt states its content
    type and dates, and excerpts are shortened so every ranked item fits (see recency.py).
    For a question about the company's offerings, their evidence-backed status lines
    come first and menu entries without a description say so (see offerings.py).
    """
    excerpts: list[str] = []
    used: list[RetrievedChunk] = []
    length = 0
    for chunk in chunks:
        excerpt = format_excerpt(len(used) + 1, chunk, recency, sections, offerings=offerings)
        if used and length + len(excerpt) > max_characters:
            break
        excerpts.append(excerpt)
        used.append(chunk)
        length += len(excerpt)
    return "\n\n".join([*context_notes(used, recency, offerings), *excerpts]), used


def context_notes(
    used: list[RetrievedChunk],
    recency: RecencyContext | None = None,
    offerings: OfferingContext | None = None,
) -> list[str]:
    """What precedes the excerpts: the date legend, then the offerings' status lines."""
    named = [item.name for item in offerings.named] if offerings is not None else []
    notes = [recency_note(recency, named)] if recency is not None else []
    if offerings is not None and (note := offering_note(offerings, used)):
        notes.append(note)
    return notes


def format_excerpt(
    number: int,
    chunk: RetrievedChunk,
    recency: RecencyContext | None = None,
    sections: Sequence[ContentSection] = (),
    *,
    with_source: bool = True,
    max_text: int | None = None,
    offerings: OfferingContext | None = None,
) -> str:
    """One numbered excerpt: label, source, labelled dates, then the text."""
    lines = [f"[{number}] {chunk.label}"]
    if with_source and chunk.url:
        lines.append(f"Source: {chunk.url}")
    lines.extend(describe_item(chunk, sections, recency))
    text = _PRICE.sub("[price not shown]", chunk.text)
    if offerings is not None and chunk.content_type == "navigation":
        text = mark_undescribed(text, offerings.host)
    if recency is not None:
        # A recency question asks for a list of items: each one's introduction is what
        # matters, and full chunks would push the last ranked items out of the budget.
        text = "Excerpt:\n" + shorten(text, RECENCY_EXCERPT_CHARACTERS)
    if max_text is not None:
        text = text[:max_text]
    return "\n".join([*lines, text])


def shorten(text: str, limit: int) -> str:
    """Cut at a paragraph or sentence end where possible, and say that it was cut."""
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    end = max(clipped.rfind("\n\n"), clipped.rfind(". ") + 1)
    return (clipped[:end] if end > limit / 2 else clipped).rstrip() + " [...]"


def to_sources(
    chunks: list[RetrievedChunk],
    max_citations: int,
    notes: list[tuple[str, str]] | None = None,
) -> list[Source]:
    """
    Deduplicated citations. Navigation chunks are excluded: a customer should never
    see a source called "Main menu" - the links they contain are in the answer itself.
    `notes`, when given (retrieval tracing), receives (chunk id, why it is not cited).
    """
    unique: dict[str, Source] = {}
    first_of: dict[str, str] = {}
    for chunk in chunks:
        if chunk.content_type == "navigation":
            if notes is not None:
                notes.append((chunk.id, "navigation chunk (never cited)"))
            continue
        key = chunk.url or chunk.title
        if key and key not in unique:
            unique[key] = Source(title=chunk.title or key, url=chunk.url)
            first_of[key] = chunk.id
        elif notes is not None:
            notes.append(
                (chunk.id, "same page as an earlier excerpt" if key else "no URL or title")
            )
    if notes is not None:
        for key in list(unique)[max_citations:]:
            notes.append((first_of[key], f"beyond maxCitations={max_citations}"))
    return list(unique.values())[:max_citations]
