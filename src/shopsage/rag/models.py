"""Data shapes shared by the retrieval pipeline, the assistant and evaluation."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document as LangChainDocument
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """A chunk that came back from the knowledge base, with how it got there."""

    id: str
    document_id: str = ""
    text: str
    title: str = ""
    url: str | None = None
    heading_path: str = ""
    headline: str = ""
    summary: str = ""
    content_type: str = "page"
    # Dated content (see site_profile.ContentSection); dates are YYYY-MM-DD.
    section: str | None = None
    published_date: str | None = None
    published_at: str | None = None
    event_start_date: str | None = None  # when an event takes place
    webinar_session_date: str | None = None  # when a webinar session takes place
    retrieval_score: float = 0.0  # fused (RRF) or dense similarity, from Qdrant
    rerank_score: float | None = None  # 0-10 relevance from the LLM reranker
    matched_queries: list[str] = Field(default_factory=list)

    @classmethod
    def from_payload(
        cls, point_id: str, score: float, payload: dict[str, Any], query: str
    ) -> RetrievedChunk:
        return cls(
            id=point_id,
            document_id=str(payload.get("document_id", "")),
            text=str(payload.get("text", "")),
            title=str(payload.get("title", "")),
            url=payload.get("url") or None,
            heading_path=str(payload.get("heading_path", "")),
            headline=str(payload.get("headline", "")),
            summary=str(payload.get("summary", "")),
            content_type=str(payload.get("content_type", "page")),
            section=payload.get("section") or None,
            published_date=payload.get("published_date") or None,
            published_at=payload.get("published_at") or None,
            event_start_date=payload.get("event_start_date") or None,
            webinar_session_date=payload.get("webinar_session_date") or None,
            retrieval_score=score,
            matched_queries=[query],
        )

    @property
    def label(self) -> str:
        return " > ".join(part for part in (self.title, self.heading_path) if part)

    @property
    def searchable_text(self) -> str:
        """Everything a keyword check (evaluation) or a reranker should look at."""
        return "\n".join(
            part for part in (self.label, self.headline, self.summary, self.text) if part
        )

    def to_langchain(self) -> LangChainDocument:
        """Convert to LangChain's Document so it plugs into LangChain chains/retrievers."""
        return LangChainDocument(
            page_content=self.text,
            metadata=self.model_dump(exclude={"text"}),
            id=self.id,
        )


class Source(BaseModel):
    """A citation shown to the customer."""

    title: str
    url: str | None = None
