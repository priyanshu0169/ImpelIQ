"""
Citation observability: which of the sources available to the answering model the
generated answer actually references. Read-only - the answer is never changed.

Four sets are kept apart:
  retrieved candidates   - what retrieval produced (in the retrieval trace)
  final context chunks   - the excerpts passed to the model (numbered [1], [2] ... with a
                           "Source: <url>" line each, see context.format_excerpt)
  available sources      - the pages of those excerpts (plus the contact page the prompt
                           names), i.e. what the model could cite
  actually cited sources - available sources the answer links to or marks with [n]

What the answers contain (surveyed on saved evaluation runs, 2026-11-17): markdown links
almost always, no bare URLs, no numbered markers. All three forms are supported.

Resolution, per citation in the answer:
  resolved    - one available source (a link to a context page: page-level, its context
                excerpts listed but not claimed individually; a marker [n]: chunk-level,
                excerpt n; a link that appears verbatim inside excerpt text: chunk-level,
                the excerpt(s) containing it; or the contact page named in the prompt)
  ambiguous   - more than one candidate (e.g. two documents normalise to the same URL, or
                the link appears in excerpts of several documents)
  unresolved  - nothing available to the model matches it
And per available source: cited, or not_present.

This is observability of references, not a judgement of citation correctness.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from urllib.parse import urlsplit

MAX_RECORDED_CITATIONS = 50
MAX_URL_CHARACTERS = 500
MAX_LINK_TEXT = 40

_MARKDOWN_LINK = re.compile(
    r"\[([^\]\n]{0,200})\]\(\s*<?(https?://[^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)"
)
_AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")
_BARE_URL = re.compile(r"https?://[^\s<>()\[\]\"']+")
_MARKER = re.compile(r"\[(\d{1,2})\](?!\()")
_TRAILING = ".,;:!?'\"*_"


def normalize_url(url: str | None) -> str | None:
    """host + path (+ query) for comparison: scheme, 'www.', fragment, trailing '/' ignored."""
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return None
    path = parts.path.rstrip("/") or "/"
    return host + path + (f"?{parts.query}" if parts.query else "")


def extract_citations(answer: str) -> list[dict]:
    """Every citation-like reference in the answer, in order of appearance (answer untouched)."""
    found: list[tuple[int, dict]] = []
    masked = answer

    def blank(match: re.Match) -> None:
        nonlocal masked
        start, end = match.span()
        masked = masked[:start] + " " * (end - start) + masked[end:]

    for match in _MARKDOWN_LINK.finditer(answer):
        found.append(
            (
                match.start(),
                {
                    "kind": "markdown link",
                    "marker": f"[{match.group(1)[:MAX_LINK_TEXT]}]",
                    "url": match.group(2),
                },
            )
        )
        blank(match)
    for match in _AUTOLINK.finditer(masked):
        found.append(
            (match.start(), {"kind": "autolink", "marker": "<link>", "url": match.group(1)})
        )
        blank(match)
    for match in _BARE_URL.finditer(masked):
        url = match.group(0).rstrip(_TRAILING)
        found.append((match.start(), {"kind": "bare URL", "marker": "(bare URL)", "url": url}))
        blank(match)
    for match in _MARKER.finditer(masked):
        found.append(
            (
                match.start(),
                {
                    "kind": "numbered marker",
                    "marker": match.group(0),
                    "number": int(match.group(1)),
                },
            )
        )
    found.sort(key=lambda item: item[0])
    citations = [item for _, item in found]
    for item in citations:
        if "url" in item:
            item["url"] = item["url"][:MAX_URL_CHARACTERS]
    return citations


def available_sources(used_chunks: Sequence, shown_sources: Sequence) -> list[dict]:
    """The pages of the context excerpts, in excerpt order (what the model could cite)."""
    shown = {normalize_url(getattr(s, "url", None)) for s in shown_sources} - {None}
    by_key: dict[str, dict] = {}
    for number, chunk in enumerate(used_chunks, start=1):
        key = normalize_url(chunk.url) or f"doc:{chunk.document_id}"
        source = by_key.setdefault(
            key,
            {
                "key": key,
                "title": chunk.title,
                "url": chunk.url,
                "document_ids": [],
                "chunk_ids": [],
                "excerpt_numbers": [],
                "content_type": chunk.content_type,
                "shown_to_visitor": key in shown,
                "status": "not_present",
            },
        )
        if chunk.document_id not in source["document_ids"]:
            source["document_ids"].append(chunk.document_id)
        source["chunk_ids"].append(chunk.id)
        source["excerpt_numbers"].append(number)
    return list(by_key.values())


def map_citations(
    answer: str,
    used_chunks: Sequence,
    shown_sources: Sequence = (),
    contact_url: str | None = None,
) -> dict:
    """Resolve each citation in `answer` against what the model was given. Pure; no I/O."""
    sources = available_sources(used_chunks, shown_sources)
    by_key = {source["key"]: source for source in sources}
    contact = normalize_url(contact_url)
    records = []
    for citation in extract_citations(answer)[:MAX_RECORDED_CITATIONS]:
        record = {
            **citation,
            "status": "unresolved",
            "mapping": None,
            "source_key": None,
            "title": None,
            "document_ids": [],
            "chunk_ids": [],
            "in_final_context": False,
            "note": "",
        }
        if citation["kind"] == "numbered marker":
            number = citation["number"]
            if 1 <= number <= len(used_chunks):
                chunk = used_chunks[number - 1]
                source = by_key[normalize_url(chunk.url) or f"doc:{chunk.document_id}"]
                record.update(
                    status="resolved",
                    mapping="chunk (excerpt number)",
                    source_key=source["key"],
                    title=source["title"],
                    url=chunk.url,
                    document_ids=[chunk.document_id],
                    chunk_ids=[chunk.id],
                    in_final_context=True,
                )
                source["status"] = "cited"
            else:
                record["note"] = f"no excerpt [{number}] was given to the model"
            records.append(record)
            continue

        key = normalize_url(citation["url"])
        source = by_key.get(key) if key else None
        if source is not None:
            if len(source["document_ids"]) > 1:
                record.update(
                    status="ambiguous",
                    source_key=source["key"],
                    document_ids=list(source["document_ids"]),
                    in_final_context=True,
                    note="several documents in context share this address",
                )
            else:
                record.update(
                    status="resolved",
                    mapping="page (link to a context source)",
                    source_key=source["key"],
                    title=source["title"],
                    document_ids=list(source["document_ids"]),
                    chunk_ids=list(source["chunk_ids"]),
                    in_final_context=True,
                    note="page-level: the excerpts of this page that were in context; "
                    "which one the link relies on is not determinable",
                )
                source["status"] = "cited"
        elif key and contact and key == contact:
            record.update(
                status="resolved",
                mapping="contact page (named in the prompt)",
                title="Contact page",
                note="supplied by the prompt instructions, not a context excerpt",
            )
        else:
            containing = (
                [chunk for chunk in used_chunks if citation["url"] in (chunk.text or "")]
                if citation.get("url")
                else []
            )
            documents = sorted({chunk.document_id for chunk in containing})
            if len(documents) == 1:
                record.update(
                    status="resolved",
                    mapping="chunk (link appears in excerpt text)",
                    document_ids=documents,
                    chunk_ids=[chunk.id for chunk in containing],
                    in_final_context=True,
                    note="the linked page itself was not in context; the address appears "
                    "verbatim in the listed excerpt(s)",
                )
            elif len(documents) > 1:
                record.update(
                    status="ambiguous",
                    document_ids=documents,
                    chunk_ids=[chunk.id for chunk in containing],
                    in_final_context=True,
                    note="the address appears in excerpts of several documents",
                )
            else:
                record["note"] = "no source available to the model matches this address"
        records.append(record)

    statuses = [record["status"] for record in records]
    cited = [s for s in sources if s["status"] == "cited"]
    return {
        "status": "recorded",
        "citations": records,
        "available_sources": sources,
        "truncated": len(extract_citations(answer)) > MAX_RECORDED_CITATIONS,
        "summary": {
            "final_context_chunks": len(used_chunks),
            "available_sources": len(sources),
            "shown_to_visitor": sum(1 for s in sources if s["shown_to_visitor"]),
            "cited_sources": len(cited),
            "available_but_uncited": len(sources) - len(cited),
            "shown_but_not_cited": sum(
                1 for s in sources if s["shown_to_visitor"] and s["status"] != "cited"
            ),
            "cited_but_not_shown": sum(1 for s in cited if not s["shown_to_visitor"]),
            "citations": len(records),
            "resolved": statuses.count("resolved"),
            "unresolved": statuses.count("unresolved"),
            "ambiguous": statuses.count("ambiguous"),
        },
    }
