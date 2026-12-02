# Adapted in part from Ed Donner's "LLM Engineering" course repository (week 5):
# the LLM chunking prompt and its field descriptions. (c) 2024 Ed Donner, MIT License;
# see THIRD_PARTY_NOTICES.md.
"""
LLM-based chunking: let a language model make chunks *more findable*.

Two strategies (chosen by `ingestion.chunkingStrategy` in the site profile):

contextual (default)
    Split deterministically (chunking.py), then ask the LLM - once per document -
    to write a short headline and a summary for each chunk that situates it in the
    whole document. The original text is never rewritten, so nothing can be lost
    or invented; the LLM only *adds* searchable context. Cheap: the model returns
    a few sentences per chunk, not the whole document again.

llm
    The week-5 "pro" approach: the LLM reads the document and decides the chunk
    boundaries itself, returning headline + summary + original text for each.
    LLMs sometimes paraphrase "original" text or drop sections, so every result is
    *verified* against the source; if it does not check out, we fall back to the
    contextual strategy for that document. Very long documents also fall back,
    because the model would have to reproduce them in full.

Any LLM failure degrades gracefully: the document is still ingested with plain
structural chunks, and a warning is logged. Enrichment improves retrieval; it must
never be the reason a page is missing from the knowledge base.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from shopsage.documents import Document
from shopsage.ingestion.chunking import Chunk, chunk_document
from shopsage.llm import structured, utility_llm
from shopsage.logging_setup import get_logger
from shopsage.site_profile import Ingestion, SiteProfile

logger = get_logger(__name__)

# Above this size the `llm` strategy would need a huge, slow, expensive response.
MAX_LLM_CHUNKING_CHARACTERS = 24_000
# How many chunks to describe in one `contextual` call.
CONTEXTUAL_BATCH_SIZE = 12
# How much of the document to show the model as background in a `contextual` call.
DOCUMENT_PREVIEW_CHARACTERS = 6_000
# The share of the document the LLM's chunks must cover to be trusted.
MINIMUM_COVERAGE = 0.85

_retry = retry(wait=wait_exponential(multiplier=1, min=2, max=30), stop=stop_after_attempt(3))


# --- Structured output schemas (what the LLM must return) -------------------------------


class ChunkContext(BaseModel):
    chunk_id: int = Field(description="The id number of the chunk being described")
    headline: str = Field(
        description="A brief heading for this chunk, a few words, the way someone would search for it"
    )
    summary: str = Field(
        description="One or two sentences that say what this chunk is about and how it fits in the document, naming the company, product or person concerned"
    )


class ChunkContexts(BaseModel):
    chunks: list[ChunkContext]


class LlmChunk(BaseModel):
    headline: str = Field(
        description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query"
    )
    summary: str = Field(
        description="A few sentences summarizing the content of this chunk to answer common questions"
    )
    original_text: str = Field(
        description="The original text of this chunk from the provided document, exactly as is, not changed in any way"
    )


class LlmChunks(BaseModel):
    chunks: list[LlmChunk]


# --- Public entry point ----------------------------------------------------------------


async def make_chunks(document: Document, profile: SiteProfile) -> list[Chunk]:
    """Chunk one document using the strategy configured in the site profile."""
    settings = profile.ingestion
    strategy = settings.chunking_strategy

    # Navigation documents are already compact, hand-structured lists: one chunk,
    # no enrichment (a summary would only blur the list it describes).
    if document.content_type == "navigation" or strategy == "structure":
        return chunk_document(document, settings)

    if strategy == "llm" and len(document.text) <= MAX_LLM_CHUNKING_CHARACTERS:
        chunks = await _llm_chunks(document, profile)
        if chunks:
            return chunks

    return await _contextual_chunks(document, profile)


# --- Strategy: contextual ----------------------------------------------------------------


async def _contextual_chunks(document: Document, profile: SiteProfile) -> list[Chunk]:
    chunks = chunk_document(document, profile.ingestion)
    enriched: list[Chunk] = []
    for start in range(0, len(chunks), CONTEXTUAL_BATCH_SIZE):
        batch = chunks[start : start + CONTEXTUAL_BATCH_SIZE]
        try:
            contexts = await _describe_chunks(document, batch, profile)
        except Exception as error:  # noqa: BLE001 - enrichment must never fail ingestion
            logger.warning(
                "chunk enrichment failed; using plain chunks",
                extra={"fields": {"url": document.url, "error": str(error)[:200]}},
            )
            contexts = {}
        for chunk in batch:
            context = contexts.get(chunk.index)
            if context:
                chunk = chunk.model_copy(
                    update={
                        "headline": context.headline.strip(),
                        "summary": context.summary.strip(),
                    }
                )
            enriched.append(chunk)
    return enriched


@_retry
async def _describe_chunks(
    document: Document, batch: list[Chunk], profile: SiteProfile
) -> dict[int, ChunkContext]:
    numbered = "\n\n".join(f"# CHUNK ID: {chunk.index}\n{chunk.body}" for chunk in batch)
    prompt = f"""
You are preparing chunks of a document for a search index used by {profile.identity.assistant_name},
the assistant on the website of {profile.identity.company_name}.

Document title: {document.title}
Document type: {document.content_type}
Document URL: {document.url or document.reference}

Here is the beginning of the document, for background:
<document>
{document.text[:DOCUMENT_PREVIEW_CHARACTERS]}
</document>

Here are chunks taken from this document:
<chunks>
{numbered}
</chunks>

For EVERY chunk, write:
- a headline: a few words, phrased the way a visitor would search for this information
- a summary: one or two sentences that situate the chunk within the whole document,
  explicitly naming the company, service, product or person it concerns.
Use only information present in the document. Respond for all {len(batch)} chunk ids.
"""
    result: ChunkContexts = await structured(utility_llm(), ChunkContexts).ainvoke(prompt)
    return {context.chunk_id: context for context in result.chunks}


# --- Strategy: llm (week-5 style) ----------------------------------------------------------


async def _llm_chunks(document: Document, profile: SiteProfile) -> list[Chunk] | None:
    """Ask the LLM to chunk the document; return None when the result can't be trusted."""
    try:
        result = await _ask_for_chunks(document, profile)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "LLM chunking failed; falling back to contextual",
            extra={"fields": {"url": document.url, "error": str(error)[:200]}},
        )
        return None

    chunks = _verified(document, result.chunks, profile.ingestion)
    if chunks is None:
        logger.warning(
            "LLM chunks did not match the source text; falling back to contextual",
            extra={"fields": {"url": document.url}},
        )
    return chunks


@_retry
async def _ask_for_chunks(document: Document, profile: SiteProfile) -> LlmChunks:
    how_many = len(document.text) // profile.ingestion.llm_average_chunk_characters + 1
    prompt = f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the website of a company called {profile.identity.company_name}.
The document is of type: {document.content_type}
The document title is: {document.title}
The document has been retrieved from: {document.url or document.reference}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned across the chunks - don't leave anything out.
This document should probably be split into at least {how_many} chunks, but you can have more or less as appropriate, ensuring that there are individual chunks to answer specific questions.
There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document.text}

Respond with the chunks.
"""
    return await structured(utility_llm(), LlmChunks).ainvoke(prompt)


def _squash(text: str) -> str:
    """Lower-case and collapse whitespace/markdown so trivial differences don't count."""
    return re.sub(r"[\s#*_`>]+", " ", text).strip().lower()


def _verified(
    document: Document, llm_chunks: list[LlmChunk], settings: Ingestion
) -> list[Chunk] | None:
    """
    Keep the LLM's chunks only if they are faithful to the source:
      * each chunk's "original text" must really appear in the document, and
      * together they must cover most of the document.
    """
    source = _squash(document.text)
    if not llm_chunks or not source:
        return None

    covered = [False] * len(source)
    chunks: list[Chunk] = []
    for index, llm_chunk in enumerate(llm_chunks):
        body = llm_chunk.original_text.strip()
        position = source.find(_squash(body))
        if not body or position < 0:
            return None  # paraphrased or invented text: reject the whole result
        for offset in range(position, position + len(_squash(body))):
            covered[offset] = True
        # An LLM chunk far beyond the configured size means the model did not really
        # chunk the document; treat it like any other untrustworthy result.
        if len(body) > settings.max_chunk_characters * 2:
            return None
        chunks.append(
            Chunk(
                index=index,
                body=body,
                headline=llm_chunk.headline.strip(),
                summary=llm_chunk.summary.strip(),
            )
        )

    coverage = sum(covered) / len(covered)
    return chunks if coverage >= MINIMUM_COVERAGE else None
