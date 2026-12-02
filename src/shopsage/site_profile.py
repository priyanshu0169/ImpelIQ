"""
The site profile: everything about *the website being served*.

The JSON file uses camelCase keys (it is shared with the browser widget and the
original Node.js project). Pydantic converts them to snake_case attributes, so
Python code reads `profile.retrieval.top_k` while the file says `"topK"`.

Nothing in the codebase names a company. Change this file and the same code
serves a different website.
"""

from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from shopsage.settings import get_settings

# The closed set of content kinds. A closed set because it is used as a retrieval
# filter: an open string would drift into "policy", "policies", "Policy" ...
ContentType = Literal["page", "faq", "guide", "policy", "blog", "navigation", "other"]
CONTENT_TYPES: tuple[str, ...] = ("page", "faq", "guide", "policy", "blog", "navigation", "other")


class ProfileModel(BaseModel):
    """Base class: camelCase in JSON, snake_case in Python, unknown keys rejected."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="forbid",  # a typo in the JSON should fail loudly, not be ignored
        frozen=True,
    )


class Identity(ProfileModel):
    site_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    company_name: str = Field(min_length=1, max_length=120)
    assistant_name: str = Field(min_length=1, max_length=60)
    website_url: str | None = None
    support_email: str | None = None
    support_url: str | None = None


class Localization(ProfileModel):
    locale: str = "en-US"
    currency: str = "USD"
    timezone: str = "UTC"


class Prompts(ProfileModel):
    system_prompt: str = Field(min_length=20, max_length=12_000)
    welcome_message: str
    fallback_message: str
    no_answer_message: str
    quick_replies: list[str] = Field(default_factory=list, max_length=8)


class Branding(ProfileModel):
    primary_color: str = "#111827"
    accent_color: str = "#2563eb"
    surface_color: str = "#ffffff"
    position: Literal["bottom-right", "bottom-left"] = "bottom-right"
    launcher_label: str = "Ask us"
    avatar_url: str | None = None


class Retrieval(ProfileModel):
    """
    How a question becomes context. Every advanced technique can be switched off
    here, which is what lets the evaluation dashboard measure each one's value.
    """

    # --- The basics (same meaning as the original project) ---
    top_k: int = Field(default=8, ge=1, le=50)  # chunks handed to the answering model
    min_score: float = Field(default=0.35, ge=0, le=1)  # dense similarity floor
    max_per_source: int = Field(default=3, ge=1, le=20)  # stop one page crowding out others
    max_context_characters: int = Field(default=16_000, ge=500, le=120_000)
    max_citations: int = Field(default=3, ge=0, le=10)

    # --- Advanced RAG techniques ---
    candidates_per_query: int = Field(default=20, ge=1, le=100)  # retrieved per search query
    query_rewriting: bool = True  # turn "and in Europe?" into a standalone question
    multi_query: bool = True  # search several phrasings / sub-questions
    max_queries: int = Field(default=3, ge=1, le=6)
    hybrid_search: bool = True  # meaning (dense) + exact words (BM25 sparse)
    metadata_filtering: bool = True  # let the planner target content types
    reranking: bool = True  # an LLM re-orders candidates by true relevance
    rerank_candidates: int = Field(default=20, ge=2, le=60)
    min_rerank_score: float = Field(default=3.0, ge=0, le=10)  # 0-10 scale; below = irrelevant
    context_compression: bool = False  # strip irrelevant sentences from chunks (extra LLM call)

    # --- Recency ("latest", "most recent", "upcoming") ---
    # Only questions that explicitly ask for the newest or upcoming items are affected.
    recency: bool = True  # date-aware candidates and ordering for those questions
    recency_candidates: int = Field(default=10, ge=1, le=30)  # newest dated documents added
    # Relevance a chunk needs before its date may decide its position (0-10 rerank scale):
    # below this it keeps its relevance order, so newer never beats relevant.
    recency_min_rerank_score: float = Field(default=5.0, ge=0, le=10)


class Ingestion(ProfileModel):
    """How documents become chunks."""

    max_chunk_characters: int = Field(default=2400, ge=200, le=20_000)
    min_chunk_characters: int = Field(default=300, ge=0, le=4000)
    overlap_characters: int = Field(default=200, ge=0, le=2000)
    split_on_heading_level: int = Field(default=3, ge=1, le=6)
    include_heading_path: bool = True

    # How chunks are made:
    #   structure  - deterministic split on headings/paragraphs/sentences. Free, fast.
    #   contextual - structure split, then an LLM writes a headline + summary for each
    #                chunk that situates it in its document (default; cheap and robust).
    #   llm        - the LLM decides the chunk boundaries itself (the week-5 approach),
    #                verified against the source text, falling back to `structure`.
    chunking_strategy: Literal["structure", "contextual", "llm"] = "contextual"
    llm_average_chunk_characters: int = Field(default=1200, ge=200, le=10_000)
    enrichment_concurrency: int = Field(default=4, ge=1, le=32)


class Conversation(ProfileModel):
    max_history_messages: int = Field(default=12, ge=2, le=50)
    max_stored_messages: int | None = Field(default=None, ge=2, le=1000)
    max_prompt_messages: int | None = Field(default=None, ge=2, le=200)
    max_user_message_length: int = Field(default=2000, ge=50, le=8000)
    session_idle_timeout_minutes: int = Field(default=60, ge=1, le=1440)

    @property
    def stored_limit(self) -> int:
        return self.max_stored_messages or self.max_history_messages

    @property
    def prompt_limit(self) -> int:
        return min(self.max_prompt_messages or self.max_history_messages, self.stored_limit)


class Features(ProfileModel):
    knowledge_search: bool = True
    streaming: bool = True
    # Commerce flags are accepted so an existing profile still loads; commerce tools
    # are not part of this Python port (see README, "What was not ported").
    product_search: bool = False
    product_comparison: bool = False
    recommendations: bool = False
    cart: bool = False
    coupons: bool = False
    order_tracking: bool = False
    recipes: bool = False
    wine_pairings: bool = False


class Integrations(ProfileModel):
    backend_url: str
    magento_api_url: str | None = None


class ClassifyRule(ProfileModel):
    pattern: str
    content_type: ContentType

    @field_validator("pattern")
    @classmethod
    def _must_compile(cls, value: str) -> str:
        re.compile(value)
        return value


class DateRange(ProfileModel):
    """Inclusive calendar dates (YYYY-MM-DD) in which a site's publication dates mean nothing."""

    start: date = Field(alias="from")
    end: date = Field(alias="to")
    reason: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _ordered(self) -> DateRange:
        if self.end < self.start:
            raise ValueError(f"date range ends ({self.end}) before it starts ({self.start})")
        return self

    def contains(self, day: date) -> bool:
        return self.start <= day <= self.end


class WebsiteSource(ProfileModel):
    """One website to crawl. Everything site-specific lives here, never in the scraper."""

    type: Literal["website"] = "website"
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    enabled: bool = True
    content_type: ContentType = "page"
    classify: list[ClassifyRule] = Field(default_factory=list, max_length=50)
    start_urls: list[str] = Field(default_factory=list, max_length=200)
    sitemaps: list[str] = Field(default_factory=list, max_length=50)
    include: list[str] = Field(default_factory=list, max_length=100)
    exclude: list[str] = Field(default_factory=list, max_length=100)
    allowed_hosts: list[str] = Field(default_factory=list, max_length=50)
    max_depth: int = Field(default=3, ge=0, le=20)
    max_pages: int = Field(default=500, ge=1, le=50_000)
    requests_per_second: float = Field(default=1.0, gt=0, le=50)
    respect_robots_txt: bool = True
    max_document_characters: int = Field(default=200_000, ge=200, le=1_000_000)
    # Publication dates inside these ranges are recorded as unknown, e.g. the week a CMS
    # migration re-stamped every imported post with the import date.
    untrusted_date_ranges: list[DateRange] = Field(default_factory=list, max_length=20)
    # CSS selector of the element that shows an event's own dates ("May 17-20, 2026").
    event_date_selector: str | None = None
    # ... and a webinar's session date ("Wednesday, October 14, 2026"). Stored apart from
    # the publication date: when a session takes place is not when its page was published.
    webinar_date_selector: str | None = None

    @field_validator("include", "exclude")
    @classmethod
    def _patterns_compile(cls, values: list[str]) -> list[str]:
        for value in values:
            re.compile(value)
        return values

    @model_validator(mode="after")
    def _needs_a_starting_point(self) -> WebsiteSource:
        if not self.start_urls and not self.sitemaps:
            raise ValueError(f"source '{self.id}' needs at least one startUrl or sitemap")
        return self


class ContentSection(ProfileModel):
    """
    A family of dated items (news, blog posts, case studies, events ...) that a recency
    question can ask about. Finer than a content type: case studies and events are both
    `guide`, but "the latest case studies" must not be answered with events.
    """

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    label: str = Field(min_length=1, max_length=60)  # plural, as said in an answer: "case studies"
    # Singular, shown as each excerpt's content type ("case study"); defaults to `label`.
    item_label: str | None = Field(default=None, max_length=60)
    url_pattern: str  # regex searched in the document URL
    # Regexes that name the section in a question, matched case-insensitively from a
    # word start: "case stud" matches "case studies".
    query_terms: list[str] = Field(min_length=1, max_length=20)
    # Which date orders the section for "latest" questions: when it was published, or
    # when the event starts.
    date_field: Literal["published", "event_start"] = "published"
    # When an item takes place, if it does: what "upcoming" questions compare with today.
    # Events: their start date. Webinars: the session date - which never stands in for
    # the publication date, so a session alone never makes a webinar "latest".
    session_date_field: Literal["event_start", "webinar_session"] | None = None
    # False when many items have no trustworthy date: answers must then say the order is
    # partial instead of calling anything "the newest".
    dates_reliable: bool = True

    @property
    def session_field(self) -> Literal["event_start", "webinar_session"] | None:
        """The "takes place on" date; an event section ordered by start date has one."""
        if self.session_date_field:
            return self.session_date_field
        return "event_start" if self.date_field == "event_start" else None

    @property
    def singular(self) -> str:
        return self.item_label or self.label

    @field_validator("url_pattern")
    @classmethod
    def _pattern_compiles(cls, value: str) -> str:
        re.compile(value)
        return value

    @field_validator("query_terms")
    @classmethod
    def _terms_compile(cls, values: list[str]) -> list[str]:
        for value in values:
            re.compile(value)
        return values

    def named_in(self, question: str) -> bool:
        return any(
            re.search(rf"\b(?:{term})", question, re.IGNORECASE) for term in self.query_terms
        )


class OfferingEvidence(ProfileModel):
    """An exact quotation from the indexed content, and the document it is in."""

    # The document's reference: its URL, or for a menu `{origin}#navigation/{region}/{slug}`.
    source: str = Field(min_length=1, max_length=500)
    # Exact text of one stored chunk (whitespace may differ); `shopsage check-offerings`
    # fails when it is no longer there.
    quote: str = Field(min_length=10, max_length=600)

    @property
    def from_menu(self) -> bool:
        return "#navigation/" in self.source


class Offering(ProfileModel):
    """
    A product or platform, as the company's own pages describe it. Every claim is a
    quotation (`evidence`); the first one is the defining excerpt that an answer about the
    offering always gets to see.
    """

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    name: str = Field(min_length=1, max_length=80)
    # Other ways the site or a visitor writes the name ("lumìk", "lumik"). Matched whole-word,
    # case-insensitively, with ’ and ` read as '.
    spellings: list[str] = Field(default_factory=list, max_length=20)
    # What the source calls it ("AI Governance as a Service platform"): must occur in a quote.
    kind: str = Field(min_length=1, max_length=120)
    # current: named on the site's current pages or menus. historical: the site itself names
    # a successor or says it ended. uncertain: neither - never inferred from a page's age.
    status: Literal["current", "historical", "uncertain"]
    # The name the site says it goes by now ("ALC Scholar (Now lumi’k)"): must occur in a quote.
    successor: str | None = Field(default=None, max_length=80)
    # Its own link where the site gives one (a menu entry); must occur in a quote.
    link: str | None = Field(default=None, max_length=500)
    # True when the site names the offering but says little about it: answers must say so.
    limited_description: bool = False
    evidence: list[OfferingEvidence] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def _successor_means_historical(self) -> Offering:
        if self.successor and self.status != "historical":
            raise ValueError(f"offering '{self.id}': only a historical offering has a successor")
        return self

    @property
    def names(self) -> list[str]:
        return [self.name, *self.spellings]


class Offerings(ProfileModel):
    """The company's products and platforms, each backed by quotations from its own pages."""

    # Regexes that make a question ask what the company offers ("what products ..."),
    # matched case-insensitively from a word start.
    query_terms: list[str] = Field(default_factory=list, max_length=20)
    items: list[Offering] = Field(default_factory=list, max_length=100)

    @field_validator("query_terms")
    @classmethod
    def _terms_compile(cls, values: list[str]) -> list[str]:
        for value in values:
            re.compile(value)
        return values

    @model_validator(mode="after")
    def _names_unique(self) -> Offerings:
        ids = [item.id for item in self.items]
        names = [name.lower() for item in self.items for name in item.names]
        for kind, values in (("offering id", ids), ("offering name or spelling", names)):
            duplicates = {value for value in values if values.count(value) > 1}
            if duplicates:
                raise ValueError(f"duplicate {kind}s: {sorted(duplicates)}")
        return self

    def asked_about_in(self, question: str) -> bool:
        return any(
            re.search(rf"\b(?:{term})", question, re.IGNORECASE) for term in self.query_terms
        )


class Content(ProfileModel):
    sources: list[WebsiteSource] = Field(default_factory=list, max_length=50)
    sections: list[ContentSection] = Field(default_factory=list, max_length=20)
    offerings: Offerings = Offerings()

    @model_validator(mode="after")
    def _unique_ids(self) -> Content:
        for kind, ids in (
            ("content source", [source.id for source in self.sources]),
            ("section", [section.id for section in self.sections]),
        ):
            duplicates = {item for item in ids if ids.count(item) > 1}
            if duplicates:
                raise ValueError(f"duplicate {kind} ids: {sorted(duplicates)}")
        return self

    def section_for(self, url: str | None) -> ContentSection | None:
        """The first section whose URL pattern matches (None for undated pages)."""
        if not url:
            return None
        return next((s for s in self.sections if re.search(s.url_pattern, url)), None)

    def section(self, section_id: str) -> ContentSection | None:
        return next((s for s in self.sections if s.id == section_id), None)


class SiteProfile(ProfileModel):
    identity: Identity
    localization: Localization = Localization()
    prompts: Prompts
    branding: Branding = Branding()
    retrieval: Retrieval = Retrieval()
    ingestion: Ingestion = Ingestion()
    conversation: Conversation = Conversation()
    features: Features = Features()
    integrations: Integrations
    content: Content = Content()

    # --- Template rendering ------------------------------------------------------
    def render(self, template: str) -> str:
        """Replace {{assistantName}} and {{companyName}} placeholders in copy."""
        values = {
            "assistantName": self.identity.assistant_name,
            "companyName": self.identity.company_name,
        }
        return re.sub(
            r"\{\{\s*([A-Za-z][A-Za-z0-9_]*)\s*\}\}",
            lambda match: values.get(match.group(1), match.group(0)),
            template,
        )


def load_site_profile(path: Path) -> SiteProfile:
    """Read and validate a site profile JSON file."""
    with open(path, encoding="utf-8") as handle:
        return SiteProfile.model_validate(json.load(handle))


@lru_cache(maxsize=1)
def get_site_profile() -> SiteProfile:
    """The profile named by SITE_PROFILE_PATH, loaded once per process."""
    return load_site_profile(get_settings().site_profile_path)
