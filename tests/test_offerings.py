"""
The offering inventory: products and platforms as the company's own pages describe them.

The pure parts first (validation, name matching, status lines, menu entries, defining
excerpts within the per-page cap), then the whole pipeline offline: a fake website is
crawled into Qdrant and questions go through the real retriever with the fake models.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

import shopsage.ingestion.pipeline as pipeline_module
from shopsage.ingestion.pipeline import IngestionPipeline
from shopsage.ingestion.snapshots import SnapshotWriter
from shopsage.rag.context import build_context
from shopsage.rag.models import RetrievedChunk
from shopsage.rag.offerings import (
    DEFINING_QUERY,
    OfferingContext,
    check_offerings,
    detect_offerings,
    evidence_document_ids,
    mark_undescribed,
    mentioned,
    offering_note,
    own_text,
    with_defining_excerpts,
    with_offering_mentions,
)
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.scraper import WebsiteCrawler
from shopsage.settings import PROJECT_ROOT
from shopsage.site_profile import ClassifyRule, Offering, Offerings, load_site_profile
from shopsage.vector_store import KnowledgeStore

HOST = "acme-learning.example"
GRC = "https://acme-learning.example/services/grc"
PRODUCTS_MENU = "https://acme-learning.example#navigation/primary/products"
AIVIA_QUOTE = (
    "Powered by AIvia, our AI Governance as a Service platform, organizations can establish "
    "governance frameworks, security controls, risk management processes, and continuous "
    "compliance for Generative AI, LLMs, AI agents, and enterprise AI systems."
)


def offering(**fields) -> Offering:
    return Offering.model_validate(fields)


LUMIK = offering(
    id="lumik", name="lumi'k", spellings=["lumìk", "lumik"],
    kind="AI-powered creation-to-monetization knowledge platform", status="current",
    link="https://lumik-platform.example/",
    evidence=[
        {"source": "https://acme-learning.example/",
         "quote": "Industry’s only AI-powered creation-to-monetization knowledge platform Discover lumi`k"},
        {"source": PRODUCTS_MENU, "quote": "lumìk Link: https://lumik-platform.example/"},
    ],
)  # fmt: skip
AI_HUB = offering(
    id="lumik-ai-hub", name="lumi'k AI Hub", spellings=["lumìk AI Hub"],
    kind="suite of AI-as-a-Service solutions", status="current", limited_description=True,
    link="https://lumik-platform.example/ai-hub/ai-accelerators",
    evidence=[
        {"source": "https://acme-learning.example/news/content-analyzer",
         "quote": "the lumi’k AI Hub, a suite of AI-as-a-Service solutions to accelerate content creation"},
        {"source": PRODUCTS_MENU, "quote": "lumìk AI Hub Link: https://lumik-platform.example/ai-hub/ai-accelerators"},
    ],
)  # fmt: skip
ORA = offering(
    id="ora", name="ORA", kind="AI super agent", status="current",
    evidence=[{"source": "https://acme-learning.example/",
               "quote": "ORA is the AI super agent built to coordinate publishing workflows end to end."}],
)  # fmt: skip
AIVIA = offering(
    id="aivia", name="AIvia", kind="AI Governance as a Service platform", status="current",
    evidence=[{"source": GRC, "quote": AIVIA_QUOTE}],
)  # fmt: skip
ALC_SCHOLAR = offering(
    id="alc-scholar", name="ALC Scholar", spellings=["AcmeCentral Scholar"],
    kind="cloud-hosted, content-agnostic platform", status="historical", successor="lumi'k",
    evidence=[{"source": "https://acme-learning.example/news/alc-scholar-2-0",
               "quote": "ALC Scholar (Now lumi’k) is a cloud-hosted, content-agnostic platform"}],
)  # fmt: skip
READER = offering(
    id="reader", name="Companion as a Service", kind="reader", status="uncertain",
    evidence=[{"source": "https://acme-learning.example/news/suite",
               "quote": "which also includes eBooks, Journals, Companion as a Service"}],
)  # fmt: skip
INVENTORY = Offerings(
    query_terms=["products\\b", "platforms\\b", "offerings\\b"],
    items=[LUMIK, AI_HUB, ORA, AIVIA, ALC_SCHOLAR, READER],
)


def stored(cid: str, text: str, url: str | None = GRC, **fields) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid, document_id=f"doc-{url}", text=text, title=f"title {url}", url=url, **fields
    )


# --- The inventory is checked against the knowledge base -------------------------------------


def test_every_quotation_must_be_in_its_document():
    grc_id = evidence_document_ids(AIVIA.evidence[0], "site", ["web"])[0]
    good = RetrievedChunk(
        id="1", document_id=grc_id, text="Intro.\n\n" + AIVIA_QUOTE.replace(", ", ",\n")
    )
    elsewhere = RetrievedChunk(id="2", document_id="doc_other", text=AIVIA_QUOTE)

    [ok] = check_offerings(Offerings(items=[AIVIA]), [good, elsewhere], "site", ["web"])
    assert ok.problems == [] and ok.defining == good  # whitespace may differ

    [moved] = check_offerings(Offerings(items=[AIVIA]), [elsewhere], "site", ["web"])
    assert moved.problems == [f"quote 1: {GRC} is not in the knowledge base"]

    changed = good.model_copy(update={"text": AIVIA_QUOTE.replace("Generative AI", "GenAI")})
    [stale] = check_offerings(Offerings(items=[AIVIA]), [changed], "site", ["web"])
    assert stale.problems == [f"quote 1: not found in {GRC}"]


def test_kind_successor_and_link_must_each_occur_in_a_quotation():
    renamed = ALC_SCHOLAR.model_copy(update={"kind": "learning system", "successor": "lumi'k LMS"})
    linked = ORA.model_copy(update={"link": "https://acme-learning.example/ora"})
    items = Offerings(items=[renamed, linked])
    checks = check_offerings(items, [], "site", ["web"])
    assert "kind 'learning system' does not occur in any quote" in checks[0].problems
    assert 'successor "lumi\'k LMS" does not occur in any quote' in checks[0].problems
    assert "link 'https://acme-learning.example/ora' does not occur in any quote" in checks[1].problems


def test_the_profile_rejects_unsupported_status_claims():
    with pytest.raises(ValidationError, match="only a historical offering has a successor"):
        Offering.model_validate({**ORA.model_dump(by_alias=True), "successor": "ORA 2"})
    with pytest.raises(ValidationError, match="duplicate offering name or spellings"):
        Offerings(items=[LUMIK, LUMIK.model_copy(update={"id": "lumik-copy"})])


def test_the_shipped_inventory_has_the_investigated_offerings():
    items = load_site_profile(PROJECT_ROOT / "config" / "site-profile.json").content.offerings.items
    status = {item.name: item.status for item in items}
    assert {name: status[name] for name in ("ALC Scholar", "AcmeCentral Suite")} == {
        "ALC Scholar": "historical",
        "AcmeCentral Suite": "historical",
    }
    for name in ("lumi'k", "lumi'k Adaptive Learning", "lumi'k AI Hub", "lumi'k Meter",
                 "lumi'k Forge", "ORA", "AIvia", "CoachAI", "SkillMAP"):  # fmt: skip
        assert status[name] == "current"
    by_name = {item.name: item for item in items}
    assert by_name["ALC Scholar"].successor == "lumi'k"
    assert "(Now lumi’k)" in by_name["ALC Scholar"].evidence[0].quote
    assert by_name["lumi'k AI Hub"].limited_description


# --- Which offerings a question or excerpt names ----------------------------------------------


def test_every_spelling_matches_and_the_longest_name_wins():
    assert mentioned("Tell me about lumìk AI Hub and Lumi’k.", INVENTORY.items) == [AI_HUB, LUMIK]
    assert mentioned("Discover lumi`k", INVENTORY.items) == [LUMIK]
    assert mentioned("What is ora?", INVENTORY.items) == [ORA]
    assert mentioned("The SORA agent gallery", INVENTORY.items) == []
    assert mentioned("AcmeCentral Scholar (Now lumi’k)", INVENTORY.items) == [ALC_SCHOLAR, LUMIK]


def test_only_offering_questions_get_an_offering_context():
    assert detect_offerings("When was the company founded?", INVENTORY, HOST) is None
    assert detect_offerings("What services do you provide?", INVENTORY, HOST) is None
    listing = detect_offerings("What products and platforms do you offer?", INVENTORY, HOST)
    assert listing is not None and listing.listing and listing.named == []
    named = detect_offerings("What is AIvia?", INVENTORY, HOST)
    assert named is not None and named.named == [AIVIA] and not named.listing


def test_a_service_named_after_products_is_not_an_offering_question():
    """Observed live: "product engineering" made a services question list every product."""
    shipped = load_site_profile(PROJECT_ROOT / "config" / "site-profile.json").content.offerings
    question = "Do you do application development and product engineering?"
    assert detect_offerings(question, shipped, HOST) is None
    assert detect_offerings("What products does Acme Learning have?", shipped, HOST) is not None


# --- What the answering model is told -------------------------------------------------------


def context(question: str) -> OfferingContext:
    found = detect_offerings(question, INVENTORY, HOST)
    assert found is not None
    return found


def line_for(note: str, name: str) -> str:
    return next(line for line in note.splitlines() if line.startswith(f"- {name} ("))


def test_aivia_is_described_by_its_verified_definition():
    note = offering_note(context("What is AIvia?"), [])
    line = line_for(note, "AIvia")
    assert line.startswith("- AIvia (AI Governance as a Service platform): current.")
    assert f'"{AIVIA_QUOTE}" ({GRC})' in line


def test_alc_scholar_is_an_earlier_name_of_lumik_not_a_current_product():
    note = offering_note(context("Is ALC Scholar still offered?"), [])
    line = line_for(note, "ALC Scholar")
    assert "historical - the site gives it as an earlier name of lumi'k" in line
    assert "Do not present it as a separate current offering" in line
    # The site never says every feature carried over: that stays open.
    assert "does not say whether all of its features continue in lumi'k" in line
    assert "(Now lumi’k)" in line and ": current." not in line


def test_current_and_historical_offerings_get_different_lines():
    excerpt = stored("1", "ALC Scholar (Now lumi’k) and ORA", url="https://acme-learning.example/news/x")
    note = offering_note(context("What is ORA?"), [excerpt])
    assert line_for(note, "ORA").startswith("- ORA (AI super agent): current.")
    assert line_for(note, "ALC Scholar").startswith(
        "- ALC Scholar (cloud-hosted, content-agnostic platform): historical"
    )
    assert line_for(note, "lumi'k").startswith("- lumi'k (AI-powered")  # named in the excerpt


def test_an_uncertain_status_is_never_resolved_either_way():
    line = line_for(
        offering_note(context("What is Companion as a Service?"), []), "Companion as a Service"
    )
    assert "its current status is not stated on the site" in line
    assert "do not call it current or discontinued" in line


def test_a_menu_only_offering_says_its_description_is_limited_and_its_link_is_off_site():
    line = line_for(offering_note(context("What is lumi'k AI Hub?"), []), "lumi'k AI Hub")
    assert "It is listed in the acme-learning.example menu." in line
    assert (
        "Its link, https://lumik-platform.example/ai-hub/ai-accelerators, is on "
        "lumik-platform.example, a separate website, not a page on acme-learning.example." in line
    )
    assert "acme-learning.example says little more about it: say so rather than add detail." in line


def test_a_listing_question_names_every_current_offering_including_ora_and_aivia():
    note = offering_note(context("What products and platforms does Acme Learning offer?"), [])
    assert "name every current offering below" in note
    for name in ("lumi'k", "lumi'k AI Hub", "ORA", "AIvia"):
        assert line_for(note, name)
    # Historical and uncertain offerings only when the excerpts bring them up.
    assert "- ALC Scholar (" not in note and "- Companion as a Service (" not in note
    with_scholar = offering_note(
        context("What platforms do you offer?"), [stored("1", "ALC Scholar 3.0 is our flagship")]
    )
    assert line_for(with_scholar, "ALC Scholar")


def test_menu_entries_without_a_description_say_so():
    menu = (
        "## Products\n\n"
        "- lumìk Link: https://lumik-platform.example/\n"
        "- GRC - Helping organizations adopt AI. Link: https://acme-learning.example/services/grc"
    )
    assert mark_undescribed(menu, HOST) == (
        "## Products\n\n"
        "- lumìk (No description available on acme-learning.example.) Link: https://lumik-platform.example/\n"
        "- GRC - Helping organizations adopt AI. Link: https://acme-learning.example/services/grc"
    )
    nav = stored("n", menu, url=None, content_type="navigation")
    product_context, _ = build_context(
        [nav], 10_000, offerings=context("What products do you have?")
    )
    assert "- lumìk (No description available on acme-learning.example.) Link:" in product_context
    ordinary_context, _ = build_context([nav], 10_000)
    assert "No description available" not in ordinary_context


def test_ordinary_questions_get_exactly_the_context_they_got_before():
    chunk = stored(
        "1", "Founded in 2009 in Lisbon. lumi'k and ORA are ours.", url="https://x.test/about"
    )
    context_text, _ = build_context([chunk], 10_000)
    assert context_text == (
        "[1] title https://x.test/about\nSource: https://x.test/about\n"
        "Founded in 2009 in Lisbon. lumi'k and ORA are ours."
    )


# --- Defining excerpts, within the per-page cap ---------------------------------------------


def page_chunks(page: str, count: int, score: float = 9.0) -> list[RetrievedChunk]:
    return [
        stored(
            f"{page}#{i}", f"text {i}", url=f"https://acme-learning.example/{page}", rerank_score=score - i
        )
        for i in range(count)
    ]


def test_the_defining_excerpt_replaces_the_pages_lowest_excerpt_at_its_cap():
    grc = page_chunks("services/grc", 3)
    other = page_chunks("services/ai", 2)
    definition = stored("services/grc#def", AIVIA_QUOTE, url="https://acme-learning.example/services/grc")
    final = with_defining_excerpts(grc + other, [definition], max_per_source=3, top_k=8)
    assert [c.id for c in final] == [
        "services/grc#0", "services/grc#1", "services/grc#def", "services/ai#0", "services/ai#1"
    ]  # fmt: skip
    assert sum(1 for c in final if c.url == definition.url) == 3  # the cap still holds


def test_the_defining_excerpt_keeps_its_rerank_score_and_document_identity():
    grc = page_chunks("services/grc", 3)
    found = stored("services/grc#def", AIVIA_QUOTE, url="https://acme-learning.example/services/grc",
                   matched_queries=[DEFINING_QUERY])  # fmt: skip
    seen = found.model_copy(update={"rerank_score": 6.0, "matched_queries": ["What is AIvia?"]})
    [*_, last] = with_defining_excerpts(
        grc, [found], max_per_source=3, top_k=8, scored={seen.id: seen}
    )
    assert last.rerank_score == 6.0 and (last.url, last.title) == (found.url, found.title)


def test_a_page_without_excerpts_gets_its_definition_first_and_the_total_holds():
    other = page_chunks("services/ai", 8)
    definition = stored("grc#def", AIVIA_QUOTE)
    final = with_defining_excerpts(other, [definition], max_per_source=3, top_k=8)
    assert final[0] is definition and len(final) == 8
    assert "services/ai#7" not in [c.id for c in final]  # the lowest-ranked one made room


def test_nothing_changes_when_the_definition_is_already_there():
    grc = page_chunks("services/grc", 3)
    assert with_defining_excerpts(grc, [grc[2]], max_per_source=3, top_k=8) == grc


# --- Recency excerpts that name the offering ---------------------------------------------------

ORA_TITLE = (
    "Acme Learning Launches ORA: An AI Publishing Super-Agent Orchestrating 40+ Specialist Agents"
)
# The ORA launch as stored: its first chunk never names lumi'k, its second does, and its
# "Recent News" teasers (inside chunk 2, and all of chunk 3) name it for *other* news.
ORA_CHUNKS = [
    (ORA_TITLE, f"# {ORA_TITLE}\n\nORA advances the use of AI in publishing."),
    (f"{ORA_TITLE} > Time: 2 min read",
     "ORA operates as the orchestration layer of lumi’k Fabric, Acme Learning’s AI-enabled framework."),
    (f"{ORA_TITLE} > Recent News",
     "Headquartered in Springfield.\n\n## Recent News\n\nThe partnership brings AI governance into lumi’k."),
    (f"{ORA_TITLE} > Recent News > Example Society Launches New Prep Program on lumi`k LMS",
     "The platform supports teachers on lumi`k LMS."),
]  # fmt: skip
ISO_CHUNKS = [
    ("ISO/IEC 42001 Certification", "# ISO/IEC 42001 Certification\n\nA governance milestone."),
    ("ISO/IEC 42001 Certification > Recent News", "## Recent News\n\nAI governance into lumi’k."),
]


class StoredPages:
    """Stored chunks per document; filters by the fields with_offering_mentions asks for."""

    def __init__(self, pages: dict[str, list[tuple[str, str]]]):
        self.rows = [
            {"document_id": doc, "chunk_index": i, "heading_path": path, "text": text,
             "title": f"title of {doc}", "url": f"https://acme-learning.example/news/{doc}"}
            for doc, chunks in pages.items()
            for i, (path, text) in enumerate(chunks)
        ]  # fmt: skip
        self.requests: list[dict] = []

    @staticmethod
    def site_filter(site_id: str, **conditions) -> dict:
        return conditions

    async def scroll_points(self, conditions: dict, payload: bool = True):
        self.requests.append(conditions)
        for row in self.rows:
            if all(row[k] in (v if isinstance(v, list) else [v]) for k, v in conditions.items()):
                yield SimpleNamespace(id=f"{row['document_id']}#{row['chunk_index']}", payload=row)


def first_excerpt(doc: str, chunks: list[tuple[str, str]], **fields) -> RetrievedChunk:
    path, text = chunks[0]
    return RetrievedChunk(
        id=f"{doc}#0", document_id=doc, text=text, heading_path=path, title=f"title of {doc}",
        url=f"https://acme-learning.example/news/{doc}", section="news", **fields,
    )  # fmt: skip


def test_teaser_blocks_are_not_a_pages_own_words():
    assert (
        own_text(stored("1", "Ours.\n\n## Recent News\n\nlumi’k", heading_path="A")) == "Ours.\n\n"
    )
    assert own_text(stored("2", "lumi`k LMS", heading_path="A > Recent News > B")) == ""
    assert (
        own_text(stored("3", "All ours, lumi’k.", heading_path="A > How it works"))
        == "All ours, lumi’k."
    )
    assert own_text(stored("4", "## Related Blogs\n\nlumi’k", heading_path="A")) == ""


async def test_the_ora_launch_is_shown_by_its_chunk_that_names_lumik():
    store = StoredPages({"ora": ORA_CHUNKS})
    ora = first_excerpt("ora", ORA_CHUNKS, published_date="2026-10-07", rerank_score=8.0,
                        matched_queries=["(newest dated items)"])  # fmt: skip
    [shown] = await with_offering_mentions(store, "site", [ora], [LUMIK])
    assert shown.id == "ora#1"
    assert "orchestration layer of lumi’k Fabric" in shown.text
    # Only the excerpt changed.
    assert (shown.title, shown.url, shown.section, shown.published_date) == (
        ora.title, ora.url, "news", "2026-10-07",
    )  # fmt: skip
    assert (shown.rerank_score, shown.matched_queries) == (8.0, ["(newest dated items)"])


async def test_a_page_named_only_in_teasers_keeps_its_excerpt():
    store = StoredPages({"iso": ISO_CHUNKS})
    iso = first_excerpt("iso", ISO_CHUNKS)
    assert await with_offering_mentions(store, "site", [iso], [LUMIK]) == [iso]


async def test_order_and_one_excerpt_per_page_hold_and_no_other_page_is_used():
    pages = {"iso": ISO_CHUNKS, "ora": ORA_CHUNKS,
             "sample": [("Sample AI", "Sample AI governance comes into lumi’k Fabric.")]}  # fmt: skip
    store = StoredPages(pages)
    chunks = [first_excerpt(doc, pages[doc]) for doc in ("sample", "ora", "iso")]
    shown = await with_offering_mentions(store, "site", chunks, [LUMIK])
    assert [c.document_id for c in shown] == ["sample", "ora", "iso"]
    assert [c.id for c in shown] == ["sample#0", "ora#1", "iso#0"]
    # Only the pages lacking a mention were looked up, and only their own chunks.
    assert store.requests == [{"document_id": ["iso", "ora"]}]


async def test_a_mention_the_model_would_not_see_does_not_count():
    """Observed: the ISO certificate's first chunk names lumi'k only at character 1,975."""
    from shopsage.rag.context import RECENCY_EXCERPT_CHARACTERS, shorten

    def shown(text: str) -> str:
        return shorten(text, RECENCY_EXCERPT_CHARACTERS)

    late = "A governance milestone. " * 80 + "At its center is lumi’k Fabric."
    pages = {
        "iso": [("ISO", late), ("ISO > Time", "Customers adopt AI. " * 3 + "It extends lumi’k.")],
        "far": [("Far", "Nothing to see. " * 10), ("Far > More", late)],
    }
    store = StoredPages(pages)
    chunks = [first_excerpt(doc, pages[doc]) for doc in ("iso", "far")]
    shown_chunks = await with_offering_mentions(store, "site", chunks, [LUMIK], shown=shown)
    # ISO: its visible second chunk names lumi'k. Far: the only mention is past the cut.
    assert [c.id for c in shown_chunks] == ["iso#1", "far#0"]
    # Without the cut, the hidden mention would have counted and kept ISO's first chunk.
    unlimited = await with_offering_mentions(StoredPages(pages), "site", chunks, [LUMIK])
    assert unlimited[0].id == "iso#0"


async def test_an_excerpt_whose_title_names_the_offering_is_kept_without_a_lookup():
    store = StoredPages({"exsoc": [("Example Society", "The program serves teachers.")]})
    exsoc = first_excerpt("exsoc", [("Example Society", "The program serves teachers.")])
    titled = exsoc.model_copy(update={"title": "Example Society Launches Prep Program on lumi`k LMS"})
    assert await with_offering_mentions(store, "site", [titled], [LUMIK]) == [titled]
    assert store.requests == []


# --- The whole pipeline, offline --------------------------------------------------------------

FIVE_ITEMS = "present the newest few relevant ones, up to five, newest first"

ORIGIN = "https://example.test"
FILLER = "It explains the work in detail for readers who want the whole story of the project. " * 5


def page(title: str, body: str, head: str = "") -> str:
    return (
        f"<!doctype html><html lang='en'><head><title>{title}</title>{head}</head>"
        f"<body><nav><a href='/'>Home</a></nav><main><h1>{title}</h1>{body}</main></body></html>"
    )


def feature(topic: str) -> str:
    # Shares every question word with "What is AIvia?", so the fake reranker scores it 9.
    return f"<h2>What AIvia is for: {topic}</h2><p>What AIvia is for: {topic}. {FILLER}</p>"


DEFINITION = (
    "Powered by Acmegia, our AI Governance as a Service platform, organizations can "
    "establish governance frameworks and continuous compliance."
)


def news(title: str, published: str) -> str:
    return page(
        title,
        f"<p>This news article announces {title} with AIvia. {FILLER}</p>",
        f'<meta property="article:published_time" content="{published}">',
    )


def sections(title: str, published: str, *parts: tuple[str | None, str]) -> str:
    body = "".join(
        (f"<h2>{heading}</h2>" if heading else "") + f"<p>{text} {FILLER}</p>"
        for heading, text in parts
    )
    return page(title, body, f'<meta property="article:published_time" content="{published}">')


PAGES = {
    "/": page(
        "Home",
        "<p><a href='/services/grc/'>GRC</a> <a href='/about/'>About</a> "
        "<a href='/news/old-release/'>Old</a> <a href='/news/new-release/'>New</a> "
        "<a href='/news/mid-release/'>Mid</a> <a href='/news/winter-release/'>Winter</a></p>",
    ),
    "/about/": page("About us", f"<p>Acme Consulting was founded in 2009 in Lisbon. {FILLER}</p>"),
    "/news/old-release/": news("an early release", "2024-03-01T10:00:00+00:00"),
    "/news/new-release/": news("a governance partnership", "2026-10-08T10:00:00+00:00"),
    # Like the ORA launch: the offering is named only in the second section ...
    "/news/mid-release/": sections(
        "A mid-year release",
        "2025-06-01T10:00:00+00:00",
        (None, "This news article announces a mid-year release of the orchestration layer."),
        ("How it works", "The release runs as the orchestration layer of AIvia governance."),
        ("Recent News", "An older item: Acme brings AIvia to publishers."),
    ),
    # ... and like the ISO certificate, only in the teaser block about other news.
    "/news/winter-release/": sections(
        "A winter release",
        "2025-01-15T10:00:00+00:00",
        (None, "This news article announces a winter release for learning teams."),
        ("Recent News", "An older item: Acme brings AIvia to publishers."),
    ),
    "/services/grc/": page(
        "Trusted AI Governance",
        # The definition shares one question word ("aivia"), so the fake reranker gives it 3.
        f"<h2>Overview</h2><p>{DEFINITION.replace('Acmegia', 'AIvia')} {FILLER}</p>"
        + "".join(feature(topic) for topic in ("risk", "agents", "privacy", "compliance")),
    ),
}
FAKE_AIVIA = offering(
    id="aivia", name="AIvia", kind="AI Governance as a Service platform", status="current",
    evidence=[{"source": f"{ORIGIN}/services/grc", "quote": DEFINITION.replace("Acmegia", "AIvia")}],
)  # fmt: skip


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    for candidate in (path, path if path.endswith("/") else path + "/"):
        if candidate in PAGES:
            return httpx.Response(200, text=PAGES[candidate], headers={"content-type": "text/html"})
    return httpx.Response(404)


async def instant(_seconds: float) -> None:
    return None


@pytest.fixture
def profile():
    base = load_site_profile(PROJECT_ROOT / "config" / "site-profile.json")
    source = base.content.sources[0].model_copy(
        update={
            "id": "test-site", "start_urls": [f"{ORIGIN}/"], "sitemaps": [],
            "allowed_hosts": ["example.test"], "include": [], "exclude": [],
            "classify": [ClassifyRule(pattern="/news/", content_type="blog")], "max_pages": 10,
        }
    )  # fmt: skip
    inventory = Offerings(query_terms=INVENTORY.query_terms, items=[FAKE_AIVIA])
    return base.model_copy(
        update={
            "identity": base.identity.model_copy(update={"site_id": "test"}),
            "content": base.content.model_copy(
                update={"sources": [source], "offerings": inventory}
            ),
        }
    )


@pytest.fixture
async def world(settings, fake_models, profile, monkeypatch):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        pipeline_module,
        "build_crawlers",
        lambda prof, source_id=None: [
            WebsiteCrawler(s, prof.identity.site_id, client=client, sleep=instant)
            for s in prof.content.sources
        ],
    )
    store = KnowledgeStore(settings)
    report = await IngestionPipeline(profile, settings, store).run(
        snapshot=SnapshotWriter.start(settings.snapshot_path, "test")
    )
    assert report.sources[0].failures == 0
    without = profile.model_copy(
        update={"content": profile.content.model_copy(update={"offerings": Offerings()})}
    )
    yield {
        "store": store,
        "profile": profile,
        "with": AdvancedRetriever(store, profile),
        "without": AdvancedRetriever(store, without),
    }
    await client.aclose()
    await store.close()


async def test_the_fake_inventory_passes_its_own_evidence_check(world):
    from shopsage.evaluation.dataset_check import load_chunks

    chunks = await load_chunks(world["store"], "test")
    [check] = check_offerings(world["profile"].content.offerings, chunks, "test", ["test-site"])
    assert check.problems == []


async def test_the_aivia_definition_reaches_the_context_within_the_three_excerpt_cap(world):
    question = "What is AIvia?"
    before = await world["without"].retrieve(question)
    grc = f"{ORIGIN}/services/grc"
    # Without the inventory the page's three slots go to its feature sections ...
    assert sum(1 for c in before.chunks if c.url == grc) == 3
    assert not any("AI Governance as a Service" in c.text for c in before.chunks)

    after = await world["with"].retrieve(question)
    on_page = [c for c in after.chunks if c.url == grc]
    assert len(on_page) == 3  # ... and with it, still three
    definition = next(c for c in on_page if "AI Governance as a Service" in c.text)
    assert definition.rerank_score is not None  # the reranker's own score, kept
    assert definition.title == "Trusted AI Governance" and definition.url == grc
    assert after.offerings is not None and after.offerings.named[0].id == "aivia"
    context_text, used = build_context(after.chunks, 16_000, offerings=after.offerings)
    assert definition in used
    assert context_text.startswith("Offerings, as the company's own pages describe them.")


async def test_ordinary_questions_retrieve_exactly_as_before(world):
    question = "When was Acme Consulting founded?"
    with_inventory = await world["with"].retrieve(question)
    without = await world["without"].retrieve(question)
    assert with_inventory.offerings is None
    assert [c.id for c in with_inventory.chunks] == [c.id for c in without.chunks]
    assert "2009" in with_inventory.chunks[0].text


async def test_a_listing_question_brings_the_inventory_without_changing_retrieval(world):
    question = "What products and platforms does Acme offer?"
    with_inventory = await world["with"].retrieve(question)
    without = await world["without"].retrieve(question)
    assert with_inventory.offerings is not None and with_inventory.offerings.listing
    assert [c.id for c in with_inventory.chunks] == [c.id for c in without.chunks]
    context_text, _ = build_context(
        with_inventory.chunks, 16_000, offerings=with_inventory.offerings
    )
    assert "- AIvia (AI Governance as a Service platform): current." in context_text


NEWEST_FIRST = [f"{ORIGIN}/news/{slug}" for slug in ("new-release", "mid-release", "winter-release", "old-release")]  # fmt: skip


async def test_recency_questions_keep_their_date_order(world):
    question = "What is the latest news about AIvia?"
    with_inventory = await world["with"].retrieve(question)
    without = await world["without"].retrieve(question)
    assert with_inventory.recency is not None and with_inventory.offerings is not None
    # The question names AIvia, but a recency answer keeps its date order: no definition
    # is slotted in, the same pages come in the same order, one excerpt each.
    assert [c.url for c in with_inventory.chunks] == [c.url for c in without.chunks]
    news_urls = [c.url for c in with_inventory.chunks if c.section == "news"]
    assert news_urls == NEWEST_FIRST and len(set(news_urls)) == len(news_urls)


async def test_a_recency_excerpt_shows_where_its_page_names_the_offering(world):
    question = "What is the latest news about AIvia?"
    with_inventory = await world["with"].retrieve(question)
    without = await world["without"].retrieve(question)
    by_url = {c.url: c for c in with_inventory.chunks}
    before = {c.url: c for c in without.chunks}

    mid = by_url[f"{ORIGIN}/news/mid-release"]  # the ORA pattern: second chunk names it
    assert "orchestration layer of AIvia governance" in mid.text
    assert "AIvia" not in before[mid.url].text.split("## Recent News")[0]
    assert mid.id != before[mid.url].id
    # Only the excerpt changed: the item keeps its title, URL, dates and scores.
    for field in ("title", "url", "section", "published_date", "rerank_score", "matched_queries"):
        assert getattr(mid, field) == getattr(before[mid.url], field)

    winter = by_url[f"{ORIGIN}/news/winter-release"]  # named only in a teaser: unchanged
    assert winter.id == before[winter.url].id
    new = by_url[f"{ORIGIN}/news/new-release"]  # its excerpt names AIvia already
    assert new.id == before[new.url].id

    context_text, _ = build_context(
        with_inventory.chunks,
        16_000,
        with_inventory.recency,
        world["profile"].content.sections,
        with_inventory.offerings,
    )
    assert (
        "- Asked about AIvia: include every listed item whose excerpt mentions AIvia"
        in context_text
    )


async def test_a_recency_question_without_an_offering_is_unchanged(world):
    question = "What is the latest news?"
    with_inventory = await world["with"].retrieve(question)
    without = await world["without"].retrieve(question)
    assert with_inventory.offerings is None and with_inventory.recency is not None
    assert [c.id for c in with_inventory.chunks] == [c.id for c in without.chunks]
    context_text, _ = build_context(
        with_inventory.chunks, 16_000, with_inventory.recency, world["profile"].content.sections
    )
    assert "Asked about" not in context_text and FIVE_ITEMS in context_text


async def test_a_non_recency_offering_question_gets_no_recency_instructions(world):
    result = await world["with"].retrieve("What is AIvia?")
    assert result.recency is None and result.offerings is not None
    context_text, _ = build_context(result.chunks, 16_000, offerings=result.offerings)
    assert "Asked about" not in context_text and FIVE_ITEMS not in context_text
