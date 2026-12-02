"""
Knowledge explorer: what is in the knowledge base, read straight from the stored chunk
payloads.

* corpus totals, content types, sections and publication-date coverage;
* a document browser (title, URL, type, section, dates) with each document's chunks;
* data-quality checks that are exact rather than guessed:
    - one title used by several different URLs (a page carrying another page's title,
      or a site template's banner used as the title);
    - a title that shares no word with its own URL slug (listed for review only: some
      pages are simply titled differently from their address);
* the 2D/3D vector map, with the projection cached (see visualize.py).

Read-only: this module scrolls payloads; it never embeds, upserts or edits a payload.
The functions above the Gradio section are pure and are what the tests exercise.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from html import escape
from pathlib import PurePath
from urllib.parse import unquote, urlparse

import pandas as pd

from shopsage.vector_store import KnowledgeStore

# Payload fields read for inspection (everything except the vectors).
PAYLOAD_FIELDS = [
    "document_id",
    "chunk_index",
    "content_type",
    "title",
    "url",
    "heading_path",
    "headline",
    "summary",
    "text",
    "section",
    "published_date",
    "published_date_status",
    "published_date_source",
    "event_start_date",
    "webinar_session_date",
    "ingested_at",
]

NO_SECTION = "(no section)"
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = set(
    "the and for with from into that this your our you are was were how what why who when "
    "where which about over under via its a an to of in on at by or as is be".split()
)


# --- Model --------------------------------------------------------------------------------


@dataclass
class DocumentInfo:
    document_id: str
    title: str
    url: str | None
    content_type: str
    section: str | None
    published_date: str | None
    published_date_status: str | None
    event_start_date: str | None
    webinar_session_date: str | None
    chunks: list[dict] = field(default_factory=list)


@dataclass
class Corpus:
    documents: dict[str, DocumentInfo]
    chunks: int
    loaded_at: float = field(default_factory=time.time)
    seconds: float = 0.0


def build_corpus(payloads: list[dict]) -> Corpus:
    """Group chunk payloads into documents. Document-level fields come from chunk 0."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        grouped[str(payload.get("document_id") or "(no document id)")].append(payload)
    documents = {}
    for document_id, chunks in grouped.items():
        chunks.sort(key=lambda chunk: chunk.get("chunk_index") or 0)
        first = chunks[0]
        documents[document_id] = DocumentInfo(
            document_id=document_id,
            title=str(first.get("title") or ""),
            url=first.get("url") or None,
            content_type=str(first.get("content_type") or "unknown"),
            section=first.get("section") or None,
            published_date=first.get("published_date") or None,
            published_date_status=first.get("published_date_status") or None,
            event_start_date=first.get("event_start_date") or None,
            webinar_session_date=first.get("webinar_session_date") or None,
            chunks=chunks,
        )
    return Corpus(documents=documents, chunks=sum(len(c) for c in grouped.values()))


async def load_corpus(store: KnowledgeStore, site_id: str) -> Corpus:
    """Scroll every chunk payload (no vectors). Read-only."""
    started = time.perf_counter()
    payloads = [
        point.payload or {}
        async for point in store.scroll_points(store.site_filter(site_id), payload=PAYLOAD_FIELDS)
    ]
    corpus = build_corpus(payloads)
    corpus.seconds = time.perf_counter() - started
    return corpus


class CorpusCache:
    """One loaded corpus per (site, chunk count); reloaded when the count changes."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._corpus: Corpus | None = None
        self._lock = asyncio.Lock()

    async def get(self, store: KnowledgeStore, site_id: str, refresh: bool = False) -> Corpus:
        async with self._lock:
            key = (site_id, await store.count(site_id))
            if refresh or self._corpus is None or key != self._key:
                self._corpus = await load_corpus(store, site_id)
                self._key = key
            return self._corpus


# --- Summaries -----------------------------------------------------------------------------


def content_type_table(corpus: Corpus) -> pd.DataFrame:
    documents = Counter(doc.content_type for doc in corpus.documents.values())
    chunks = Counter()
    for doc in corpus.documents.values():
        chunks[doc.content_type] += len(doc.chunks)
    rows = [
        {"content type": name, "documents": documents[name], "chunks": chunks[name]}
        for name in sorted(documents, key=lambda n: (-chunks[n], n))
    ]
    return pd.DataFrame(rows, columns=["content type", "documents", "chunks"])


def section_table(corpus: Corpus) -> pd.DataFrame:
    """Per section: documents, chunks and publication-date coverage."""
    groups: dict[str, list[DocumentInfo]] = defaultdict(list)
    for doc in corpus.documents.values():
        groups[doc.section or NO_SECTION].append(doc)
    rows = []
    for section, docs in groups.items():
        dates = sorted(doc.published_date for doc in docs if doc.published_date)
        status = Counter(doc.published_date_status or "unknown" for doc in docs)
        rows.append(
            {
                "section": section,
                "documents": len(docs),
                "chunks": sum(len(doc.chunks) for doc in docs),
                "with publication date": len(dates),
                "date coverage %": round(100 * len(dates) / len(docs), 1) if docs else None,
                "untrusted dates": status.get("untrusted", 0),
                "not extracted": status.get("not_extracted", 0),
                "earliest": dates[0] if dates else None,
                "latest": dates[-1] if dates else None,
            }
        )
    rows.sort(key=lambda row: (row["section"] == NO_SECTION, -row["documents"]))
    return pd.DataFrame(rows)


def date_coverage(corpus: Corpus) -> dict:
    docs = list(corpus.documents.values())
    dates = sorted(doc.published_date for doc in docs if doc.published_date)
    status = Counter(doc.published_date_status or "unknown" for doc in docs)
    return {
        "documents": len(docs),
        "with_publication_date": len(dates),
        "earliest": dates[0] if dates else None,
        "latest": dates[-1] if dates else None,
        "status": dict(status),
        "events_with_start_date": sum(1 for doc in docs if doc.event_start_date),
        "webinars_with_session_date": sum(1 for doc in docs if doc.webinar_session_date),
    }


# --- Data quality --------------------------------------------------------------------------


def _slug_words(url: str) -> list[str]:
    segments = [segment for segment in urlparse(url).path.split("/") if segment]
    if not segments:
        return []
    return _words(unquote(segments[-1]))


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in _STOPWORDS]


def _same_word(a: str, b: str) -> bool:
    # "partner" / "partners": a shared prefix of 4+ letters counts as the same word.
    return a == b or (len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)))


def slug_overlap(title: str, url: str | None) -> float | None:
    """Share of the URL slug's words found in the title (None when the slug is too short)."""
    if not url:
        return None
    slug = _slug_words(url)
    title_words = _words(title)
    if len(slug) < 3 or not title_words:
        return None
    return sum(1 for s in slug if any(_same_word(s, t) for t in title_words)) / len(slug)


def repeated_titles(corpus: Corpus) -> pd.DataFrame:
    """Titles used by two or more different URLs, with the URL whose slug fits it least."""
    by_title: dict[str, list[DocumentInfo]] = defaultdict(list)
    for doc in corpus.documents.values():
        if doc.title and doc.url:
            by_title[doc.title].append(doc)
    rows = []
    for title, docs in by_title.items():
        urls = sorted({doc.url for doc in docs if doc.url})
        if len(urls) < 2:
            continue
        fits = [(slug_overlap(title, url), url) for url in urls]
        scored = [(score, url) for score, url in fits if score is not None]
        worst = min(scored)[1] if scored else ""
        rows.append(
            {
                "title": title,
                "URLs": len(urls),
                "content types": ", ".join(sorted({doc.content_type for doc in docs})),
                "URL that fits the title least": worst,
                "all URLs": "\n".join(urls),
            }
        )
    rows.sort(key=lambda row: (-row["URLs"], row["title"]))
    return pd.DataFrame(
        rows,
        columns=["title", "URLs", "content types", "URL that fits the title least", "all URLs"],
    )


def titles_unrelated_to_url(corpus: Corpus) -> pd.DataFrame:
    """Documents whose title shares no word with a URL slug of 3+ words (for review)."""
    rows = []
    for doc in corpus.documents.values():
        if doc.content_type == "navigation":
            continue
        overlap = slug_overlap(doc.title, doc.url)
        if overlap == 0:
            rows.append({"title": doc.title, "URL": doc.url, "content type": doc.content_type})
    rows.sort(key=lambda row: row["URL"] or "")
    return pd.DataFrame(rows, columns=["title", "URL", "content type"])


# --- Browsing ------------------------------------------------------------------------------

METADATA_ALL = "all documents"
METADATA_MISSING = "missing metadata"
METADATA_COMPLETE = "complete metadata"
METADATA_FILTERS = [METADATA_ALL, METADATA_MISSING, METADATA_COMPLETE]


def metadata_issues(doc: DocumentInfo) -> list[str]:
    """
    What a document is missing, from its stored fields only. Navigation documents have no
    page of their own, so a missing URL is not an issue for them.
    """
    issues = []
    if not doc.title:
        issues.append("no title")
    if not doc.url and doc.content_type != "navigation":
        issues.append("no URL")
    if doc.published_date_status == "untrusted":
        issues.append("untrusted date")
    elif doc.published_date_status == "not_extracted":
        issues.append("date not extracted")
    return issues


def metadata_counts(corpus: Corpus) -> Counter:
    """How many documents have each metadata issue, plus 'documents' with any issue."""
    counts: Counter = Counter()
    for doc in corpus.documents.values():
        issues = metadata_issues(doc)
        counts.update(issues)
        counts["documents"] += bool(issues)
    return counts


def documents_frame(
    corpus: Corpus,
    query: str = "",
    content_type: str = "all",
    section: str = "all",
    metadata: str = METADATA_ALL,
) -> pd.DataFrame:
    needle = query.strip().lower()
    rows = []
    for doc in corpus.documents.values():
        if content_type not in ("", "all") and doc.content_type != content_type:
            continue
        if section not in ("", "all") and (doc.section or NO_SECTION) != section:
            continue
        if needle and needle not in doc.title.lower() and needle not in (doc.url or "").lower():
            continue
        issues = metadata_issues(doc)
        if metadata == METADATA_MISSING and not issues:
            continue
        if metadata == METADATA_COMPLETE and issues:
            continue
        rows.append(
            {
                "title": doc.title,
                "URL": doc.url or "",
                "content type": doc.content_type,
                "section": doc.section or "",
                "published": doc.published_date or "",
                "date status": doc.published_date_status or "",
                "event start": doc.event_start_date or "",
                "webinar session": doc.webinar_session_date or "",
                "chunks": len(doc.chunks),
                "metadata": ", ".join(issues),
                "document id": doc.document_id,
            }
        )
    # Newest first; undated documents after the dated ones, alphabetically.
    rows.sort(key=lambda row: row["title"])
    rows.sort(key=lambda row: row["published"], reverse=True)
    rows.sort(key=lambda row: row["published"] == "")
    return pd.DataFrame(
        rows,
        columns=[
            "title",
            "URL",
            "content type",
            "section",
            "published",
            "date status",
            "event start",
            "webinar session",
            "chunks",
            "metadata",
            "document id",
        ],
    )


PAGE_SIZE = 50


def page_count(total: int, size: int = PAGE_SIZE) -> int:
    return max(1, -(-total // size))


def documents_html(frame: pd.DataFrame, limit: int = 200, page: int = 1) -> str:
    """The document list as a table: page `page` of `limit` rows each (1-based)."""
    from shopsage.ui import components as ui

    total = len(frame)
    pages = page_count(total, limit)
    page = min(max(1, int(page or 1)), pages)
    start = (page - 1) * limit
    shown = frame.iloc[start : start + limit].copy()
    shown["title"] = [
        f"<b>{escape(row['title'] or '(untitled)')}</b>"
        + (f'<span class="ss-small">{escape(row["URL"])}</span>' if row["URL"] else "")
        for _, row in shown.iterrows()
    ]
    shown["metadata"] = [
        " ".join(ui.chip(issue, "ss-warn") for issue in text.split(", "))
        if text
        else ui.chip("complete", "ss-ok")
        for text in shown["metadata"]
    ]
    # The list stays readable: the date status, event and webinar dates are on the
    # document card, the document id in its small print.
    shown = shown.drop(
        columns=["URL", "document id", "date status", "event start", "webinar session"]
    )
    if total <= limit:
        note = "1 document matches." if total == 1 else f"{total:,} documents match."
    elif page == 1:
        note = f"Showing the first {limit:,} of {total:,} matching documents (page 1 of {pages})."
    else:
        note = (
            f"Showing {start + 1:,}-{min(start + limit, total):,} of {total:,} matching documents "
            f"(page {page} of {pages})."
        )
    if total == 0:
        return ui.empty_state(
            "No document matches",
            "Try a shorter search, or set the filters back to <em>all</em>.",
            "search",
        )
    return ui.wrap(
        f'<p class="ss-muted" style="margin:4px 2px">{note} Open one below to see its passages.</p>'
        + ui.html_table(
            shown,
            numeric=("chunks",),
            html_columns=("title", "metadata"),
            max_height=460,
            missing="",
            nowrap=("published",),
        )
    )


def document_choices(frame: pd.DataFrame, limit: int = 300) -> list[tuple[str, str]]:
    """(label, document id) pairs for a dropdown, from a filtered documents frame."""
    choices = []
    for _, row in frame.head(limit).iterrows():
        label = row["title"] or "(untitled)"
        where = row["URL"] or row["content type"]
        choices.append((f"{label[:90]} — {where}", row["document id"]))
    return choices


CHUNK_COLUMNS = ["#", "headline", "summary", "text", "chars"]
CHUNK_DETAIL_COLUMNS = ["#", "heading path", "date source", "ingested at", "document id"]


def _empty_chunks() -> pd.DataFrame:
    return pd.DataFrame(columns=CHUNK_COLUMNS)


def chunks_frame(doc: DocumentInfo, text_characters: int = 600) -> pd.DataFrame:
    rows = []
    for chunk in doc.chunks:
        text = str(chunk.get("text") or "")
        rows.append(
            {
                "#": chunk.get("chunk_index"),
                "headline": chunk.get("headline") or "",
                "summary": chunk.get("summary") or "",
                "text": text[:text_characters] + ("…" if len(text) > text_characters else ""),
                "chars": len(text),
            }
        )
    return pd.DataFrame(rows, columns=CHUNK_COLUMNS)


def chunk_details_frame(doc: DocumentInfo) -> pd.DataFrame:
    """The technical side of each chunk (no text): heading path, date source, ingestion."""
    rows = [
        {
            "#": chunk.get("chunk_index"),
            "heading path": chunk.get("heading_path") or "",
            "date source": chunk.get("published_date_source") or "",
            "ingested at": chunk.get("ingested_at") or "",
            "document id": chunk.get("document_id") or doc.document_id,
        }
        for chunk in doc.chunks
    ]
    return pd.DataFrame(rows, columns=CHUNK_DETAIL_COLUMNS)


# --- Gradio tab ------------------------------------------------------------------------------


def store_identity(services) -> dict:
    """Which knowledge store this process reads (from its settings; nothing is probed)."""
    settings = services.settings
    embedded = not settings.qdrant_url
    return {
        "site_id": services.profile.identity.site_id,
        "company": services.profile.identity.company_name,
        "collection": settings.qdrant_collection,
        "mode": "embedded" if embedded else "server",
        # Internal only - never displayed (it can hold a user name or a host).
        "location": str(settings.qdrant_path) if embedded else settings.qdrant_url,
        # What the UI may show: the store folder's name, or just "Qdrant server".
        "store": store_label(str(settings.qdrant_path) if embedded else None),
    }


def store_label(location: str | None) -> str:
    """The store's folder name (no drive, user or parent folders), or 'Qdrant server'."""
    if not location:
        return "Qdrant server"
    return PurePath(location.replace(chr(92), "/")).name or "embedded store"


def summary_html(corpus: Corpus, identity: dict) -> str:
    from shopsage.ui import components as ui

    coverage = date_coverage(corpus)
    dated = coverage["with_publication_date"]
    span = f"{coverage['earliest']} → {coverage['latest']}" if coverage["earliest"] else "no dates"
    types = content_type_table(corpus)
    issues = metadata_counts(corpus)
    issue_text = (
        " · ".join(
            f"{issues[name]:,} {name}"
            for name in ("untrusted date", "date not extracted", "no title", "no URL")
            if issues[name]
        )
        or "none"
    )
    facts = ui.kpis(
        [
            ui.kpi(
                "Documents indexed", f"{len(corpus.documents):,}", "each can be opened below",
                icon_name="file", help_text="Web pages and site documents the assistant can quote from.",
            ),
            ui.kpi(
                "Searchable passages", f"{corpus.chunks:,}", "chunks the assistant searches",
                icon_name="layers",
                help_text="Each document is split into passages (chunks); search works on passages.",
            ),
            ui.kpi(
                "Content types", f"{len(types):,}",
                escape(", ".join(types["content type"].head(5).tolist())), icon_name="list",
            ),
            ui.kpi(
                "Missing metadata", f"{issues['documents']:,} documents",
                escape(issue_text) + " · filter the list below",
                "warn" if issues["documents"] else "ok", icon_name="alert",
            ),
            ui.kpi(
                "Publication dates", f"{dated:,}",
                f"{100 * dated / max(1, len(corpus.documents)):.0f}% of documents · {span}",
                icon_name="calendar",
                help_text="Dates let the assistant answer 'latest' and 'upcoming' questions.",
            ),
        ]
    )  # fmt: skip
    per_doc = corpus.chunks / len(corpus.documents) if corpus.documents else 0
    explainer = ui.callout(
        "How documents become passages",
        f"Each of the {len(corpus.documents):,} documents is split into passages of a few "
        f"paragraphs (about {per_doc:.1f} per document, {corpus.chunks:,} in total). The "
        "assistant searches passages rather than whole pages, so it can hand the model exactly "
        "the part that answers a question, and cite the page it came from.",
        icon_name="layers",
    )
    type_bars = ui.bars(
        [(row["content type"], int(row["chunks"])) for _, row in types.iterrows()], corpus.chunks
    )
    sections = section_table(corpus)
    section_bars = ui.bars(
        [(row["section"], int(row["documents"])) for _, row in sections.iterrows()],
        len(corpus.documents),
    )
    store_name = identity.get("store") or store_label(
        identity.get("location") if identity.get("mode") == "embedded" else None
    )
    store = (
        f'<p class="ss-small-note">Collection <b>{escape(identity["collection"])}</b> · store '
        f"<code>{escape(store_name)}</code> · site <code>{escape(identity['site_id'])}</code> · "
        f"loaded in {corpus.seconds:.1f} s · read-only: vectors and payloads are never changed "
        "here.</p>"
    )
    return ui.wrap(
        facts
        + explainer
        + '<div class="ss-grid-2" style="margin-top:12px">'
        + ui.card("Content types", type_bars, "passages per type", "layers")
        + (
            ui.card("Sections", section_bars, "documents per section", "list")
            if len(sections) > 1  # one section (or none) says nothing worth a chart
            else ""
        )
        + "</div>"
        + store
    )


def ingestion_html(corpus: Corpus, crawls: dict) -> str:
    """Crawl and ingestion status, from the store and the crawl snapshot manifests (read-only)."""
    from shopsage.ui import components as ui
    from shopsage.ui.overview import last_ingested, local_time

    ingested = local_time(last_ingested(corpus))
    latest = (crawls.get("crawls") or [None])[0]
    rows = [
        ("Last ingestion", ingested.strftime("%Y-%m-%d %H:%M") if ingested else "not recorded"),
    ]
    if latest:
        rows += [
            (
                "Latest crawl",
                escape(
                    f"{latest['id']} · finished "
                    + (
                        latest["finished"].strftime("%Y-%m-%d %H:%M")
                        if latest["finished"]
                        else "n/a"
                    )
                ),
            ),
            ("Pages captured", f"{latest['documents']:,}"),
            ("Pages skipped", f"{latest['skipped']:,} (filtered out by the crawl rules)"),
            (
                "Pages failed",
                ui.chip(f"{latest['failed']:,} failed", "ss-warn" if latest["failed"] else "ss-ok"),
            ),
        ]
    else:
        rows.append(("Latest crawl", "no completed crawl snapshot found"))
    partial = crawls.get("partial") or []
    if partial:
        rows.append(("Unfinished crawls", escape(", ".join(partial))))
    note = (
        '<p class="ss-small-note">Failed pages could not be fetched during the crawl; the '
        "snapshot manifest records the count, not the individual pages.</p>"
        if latest and latest["failed"]
        else ""
    )
    status = (
        ui.chip("Ready", "ss-ok") if corpus.chunks else ui.chip("Empty: run ingestion", "ss-bad")
    )
    return ui.card(
        "Crawl and ingestion", ui.kv(rows) + note, "where the knowledge comes from", "globe", status
    )


def quality_html(corpus: Corpus) -> str:
    from shopsage.ui import components as ui

    repeated = repeated_titles(corpus)
    unrelated = titles_unrelated_to_url(corpus)
    intro = ui.note(
        "Both checks are exact rules, not guesses. A title shared by several URLs usually means "
        "a page carries another page's title or a site banner, and that title is what the "
        "visitor sees on a citation card. A title sharing no word with its URL may be fine "
        "(marketing titles), so that list is for review.",
        "warn" if len(repeated) else "",
    )
    return ui.wrap(
        intro
        + ui.section_title(
            "Titles used by more than one URL", f"{len(repeated)} titles · shown on citation cards"
        )
        + ui.html_table(repeated, numeric=("URLs",), missing="")
        + ui.section_title(
            "Titles that share no word with their URL", f"{len(unrelated)} documents · for review"
        )
        + ui.html_table(unrelated)
    )


def document_html(doc: DocumentInfo) -> str:
    from shopsage.ui import components as ui

    dates = [
        ("Published", doc.published_date),
        ("Date status", doc.published_date_status),
        ("Event start", doc.event_start_date),
        ("Webinar session", doc.webinar_session_date),
    ]
    items = [
        ui.fact("Title", escape(doc.title or "(untitled)")),
        ui.fact("Content type / section", escape(f"{doc.content_type} / {doc.section or '-'}")),
        ui.fact("Chunks", str(len(doc.chunks)), "listed below"),
        ui.fact(
            "Metadata",
            escape(", ".join(metadata_issues(doc)) or "complete"),
            "from the stored fields",
        ),
    ] + [ui.fact(label, escape(value)) for label, value in dates if value]
    link = (
        f'<p>URL: <a href="{escape(doc.url)}" target="_blank" rel="noopener noreferrer">'
        f"{escape(doc.url)}</a></p>"
        if doc.url
        else '<p class="ss-muted">No URL (a navigation or site-level document).</p>'
    )
    ident = (
        '<p class="ss-muted" style="font-size:12px">Document id '
        f"<code>{escape(doc.document_id)}</code></p>"
    )
    return ui.wrap(ui.facts(items) + link + ident)


def build_knowledge_tab(services, corpus_cache: CorpusCache, projection_cache):
    """
    The Knowledge explorer tab, built inside the caller's gr.Tab. Returns the loader and
    its outputs so the dashboard can fill the tab when the page loads.
    """
    import gradio as gr

    from shopsage.ui import components as ui
    from shopsage.visualize import vector_figure

    site_id = services.profile.identity.site_id
    identity = store_identity(services)

    with gr.Row(equal_height=False, elem_classes="ss-head-row"):
        gr.HTML(
            ui.page_head(
                "Knowledge",
                "Everything the assistant can draw on: every stored document and its passages, "
                "read-only. Nothing here calls the AI gateway, except the optional question on "
                "the vector map.",
                [ui.badge(ui.READ_ONLY_BADGE, "safe")],
            )
        )
        refresh = gr.Button(
            "Reload from store",
            scale=0,
            size="sm",
            min_width=150,
            variant="secondary",
            elem_id="ss-reload-knowledge",
        )
    summary = gr.HTML(
        ui.wrap('<div class="ss-hero"><div class="txt"><h3>Loading the knowledge base…</h3>'
                "<p>Reading every stored passage (no vectors). This takes a few seconds.</p></div></div>")
    )  # fmt: skip
    ingestion = gr.HTML()

    with gr.Tabs(elem_classes="ss-subnav"):
        with gr.Tab("Documents"):
            with gr.Group(), gr.Row(equal_height=True):
                query = gr.Textbox(
                    label="Search title or URL", scale=3, placeholder="e.g. case study"
                )
                type_filter = gr.Dropdown(["all"], value="all", label="Content type", scale=1)
                section_filter = gr.Dropdown(["all"], value="all", label="Section", scale=1)
                metadata_filter = gr.Dropdown(
                    METADATA_FILTERS, value=METADATA_ALL, label="Metadata", scale=1
                )
            documents = gr.HTML()
            with gr.Row(equal_height=True, elem_classes="ss-tight"):
                previous_page = gr.Button("← Previous", size="sm", scale=0, min_width=110)
                page_number = gr.Number(
                    1, label="Page", precision=0, minimum=1, scale=0, min_width=90
                )
                next_page = gr.Button("Next →", size="sm", scale=0, min_width=110)
            document = gr.Dropdown(
                choices=[], label="Open a document to see its passages", filterable=True
            )
            document_meta = gr.HTML()
            chunks = gr.Dataframe(
                value=_empty_chunks(),
                label="Passages (chunks) of this document",
                wrap=True,
                max_height=520,
                interactive=False,
                column_widths=["5%", "20%", "25%", "42%", "8%"],
            )
            with gr.Accordion("Technical chunk metadata", open=False):
                chunk_details = gr.Dataframe(
                    value=pd.DataFrame(columns=CHUNK_DETAIL_COLUMNS),
                    wrap=True,
                    max_height=400,
                    interactive=False,
                    show_label=False,
                )

        with gr.Tab("Data quality"):
            quality = gr.HTML()

        with gr.Tab("Coverage tables"):
            types_table = gr.Dataframe(label="Content types", interactive=False)
            sections_table = gr.Dataframe(
                label="Sections and publication-date coverage", interactive=False, wrap=True
            )

        with gr.Tab("Vector map"):
            gr.Markdown(
                "Every chunk projected from its embedding to 2 or 3 dimensions, coloured by content "
                "type. The projection is computed once and cached, so later draws are instant. "
                "A question needs the AI gateway (embedding and retrieval) and is placed near its "
                "most similar chunks."
            )
            with gr.Row():
                v_question = gr.Textbox(label="Question (optional, uses the AI gateway)", scale=3)
                v_method = gr.Radio(["tsne", "pca"], value="tsne", label="Projection")
                v_dims = gr.Radio([3, 2], value=3, label="Dimensions")
                v_button = gr.Button("Draw", variant="primary")
            v_status = gr.HTML()
            v_plot = gr.Plot()

    async def load(force: bool = False):
        from shopsage.ui.overview import crawl_history

        try:
            corpus = await corpus_cache.get(services.store, site_id, refresh=force)
        except Exception as error:  # noqa: BLE001 - an unreachable store is shown, not raised
            failed = ui.error_state(
                "The knowledge base could not be read",
                f"The store did not answer ({escape(type(error).__name__)}). Check Overview → "
                "health, then use <b>Reload from store</b>.",
            )
            return (failed, "", None, None, gr.skip(), gr.skip(), "", gr.skip(), "", 1)
        types = content_type_table(corpus)
        sections = section_table(corpus)
        frame = documents_frame(corpus)
        crawls = crawl_history(services.settings.snapshot_path, site_id)
        return (
            summary_html(corpus, identity),
            quality_html(corpus),
            types,
            sections,
            gr.update(choices=["all", *types["content type"].tolist()], value="all"),
            gr.update(choices=["all", *sections["section"].tolist()], value="all"),
            documents_html(frame, PAGE_SIZE),
            gr.update(choices=document_choices(frame), value=None),
            ingestion_html(corpus, crawls),
            1,
        )

    outputs = [
        summary,
        quality,
        types_table,
        sections_table,
        type_filter,
        section_filter,
        documents,
        document,
        ingestion,
        page_number,
    ]

    async def reload():
        return await load(force=True)

    async def _frame(text, content_type, section, metadata):
        corpus = await corpus_cache.get(services.store, site_id)
        return documents_frame(
            corpus, text or "", content_type or "all", section or "all", metadata or METADATA_ALL
        )

    async def search(text, content_type, section, metadata):
        """A new search or filter starts again at page 1."""
        frame = await _frame(text, content_type, section, metadata)
        return (
            documents_html(frame, PAGE_SIZE),
            gr.update(choices=document_choices(frame), value=None),
            1,
        )

    async def turn_page(step, text, content_type, section, metadata, page):
        frame = await _frame(text, content_type, section, metadata)
        target = min(max(1, int(page or 1) + step), page_count(len(frame)))
        start = (target - 1) * PAGE_SIZE
        return (
            documents_html(frame, PAGE_SIZE, target),
            gr.update(choices=document_choices(frame.iloc[start:]), value=None),
            target,
        )

    def _no_details():
        return pd.DataFrame(columns=CHUNK_DETAIL_COLUMNS)

    async def open_document(document_id):
        if not document_id:
            return "", _empty_chunks(), _no_details()
        corpus = await corpus_cache.get(services.store, site_id)
        doc = corpus.documents.get(document_id)
        if doc is None:
            gone = ui.wrap(ui.note("That document is no longer in the store.", "warn"))
            return gone, _empty_chunks(), _no_details()
        return document_html(doc), chunks_frame(doc), chunk_details_frame(doc)

    async def draw(question, method, dims):
        question = (question or "").strip()
        options = {"dimensions": int(dims), "method": method, "cache": projection_cache}
        try:
            figure = await vector_figure(
                services.store,
                site_id,
                question=question or None,
                retriever=services.retriever if question else None,
                **options,
            )
            return figure, ""
        except Exception as error:  # noqa: BLE001 - reported to the operator; map still drawn
            if not question:
                raise
            figure = await vector_figure(services.store, site_id, **options)
            message = (
                "The question could not be placed: the AI gateway (embedding or retrieval) "
                f"did not answer ({type(error).__name__}). The map shows the stored chunks only."
            )
            return figure, ui.wrap(ui.note(message, "warn"))

    refresh.click(reload, outputs=outputs)
    # Search as you type: the corpus is already in memory, and "always_last" drops the
    # intermediate keystrokes when typing is faster than the server.
    for trigger in (
        query.input,
        query.submit,
        type_filter.input,
        section_filter.input,
        metadata_filter.input,
    ):
        trigger(
            search,
            [query, type_filter, section_filter, metadata_filter],
            [documents, document, page_number],
            trigger_mode="always_last",
        )
    filters = [query, type_filter, section_filter, metadata_filter, page_number]
    paged = [documents, document, page_number]

    async def previous(*values):
        return await turn_page(-1, *values)

    async def following(*values):
        return await turn_page(1, *values)

    async def jump(*values):
        return await turn_page(0, *values)

    previous_page.click(previous, filters, paged, show_progress="hidden")
    next_page.click(following, filters, paged, show_progress="hidden")
    page_number.submit(jump, filters, paged, show_progress="hidden")
    document.change(open_document, document, [document_meta, chunks, chunk_details])
    v_button.click(draw, [v_question, v_method, v_dims], [v_plot, v_status])
    return load, outputs
