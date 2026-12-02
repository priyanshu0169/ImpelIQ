"""
Reranking: let an LLM re-order the retrieved candidates by real relevance.

Vector search compares a question and a chunk *separately* embedded; it is fast but
approximate. A reranker reads the question and each chunk *together*, like a
person would, so it can tell "the return window is 30 days" from "returns are
handled by our support team" - which a similarity score often cannot.

Unlike the week-5 version, which returns only an order, this asks for a 0-10 score
per chunk. The scores give us two extra things:
  * a relevance floor: chunks below `minRerankScore` are dropped as noise, and
  * an honest "I don't know": when *nothing* clears the floor, the assistant says
    it could not find the answer instead of improvising from loosely related text.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from shopsage.llm import structured, utility_llm
from shopsage.logging_setup import get_logger
from shopsage.rag.models import RetrievedChunk
from shopsage.rag.recency import RecencyContext, describe_item
from shopsage.site_profile import ContentSection

logger = get_logger(__name__)

# How much of each chunk the reranker reads (keeps the prompt - and the bill - bounded).
MAX_CHARACTERS_PER_CHUNK = 1500


class ChunkRelevance(BaseModel):
    chunk_id: int = Field(description="The chunk id number")
    score: int = Field(
        description="How useful this chunk is for answering the question: 0 = irrelevant, 5 = partially useful, 10 = directly answers it"
    )


class RerankResult(BaseModel):
    ranking: list[ChunkRelevance] = Field(
        description="Every chunk id provided, ordered from most to least relevant, each with its score"
    )


def _header(
    chunk: RetrievedChunk, recency: RecencyContext | None, sections: Sequence[ContentSection]
) -> str:
    # Dates are shown only for recency questions, where "how recent" is part of
    # "how useful" - with the same labels the answering model sees. Every other question
    # gets exactly the listing it always got.
    lines = describe_item(chunk, sections, recency) if recency is not None else []
    return "\n".join([f"From: {chunk.label}", *lines])


@retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(2), reraise=True)
async def _score(
    question: str,
    chunks: list[RetrievedChunk],
    recency: RecencyContext | None = None,
    sections: Sequence[ContentSection] = (),
) -> RerankResult:
    listing = "\n\n".join(
        f"# CHUNK ID: {index}\n{_header(chunk, recency, sections)}\n"
        f"{chunk.text[:MAX_CHARACTERS_PER_CHUNK]}"
        for index, chunk in enumerate(chunks, start=1)
    )
    prompt = f"""
You are a document re-ranker.
You are given a question and chunks of text retrieved from a knowledge base.
Score every chunk from 0 to 10 for how useful it is in answering the question, and order them
from most to least relevant. Include ALL {len(chunks)} chunk ids.

Question: {question}

Chunks:

{listing}
"""
    return await structured(utility_llm(), RerankResult).ainvoke(prompt)


async def rerank(
    question: str,
    chunks: list[RetrievedChunk],
    recency: RecencyContext | None = None,
    sections: Sequence[ContentSection] = (),
) -> list[RetrievedChunk]:
    """Return the chunks re-ordered best-first, each with a `rerank_score`."""
    # Even a single candidate is scored: "the only thing found" is not the same as
    # "relevant", and the score floor is what lets the assistant say "I don't know".
    if not chunks:
        return chunks
    try:
        result = await _score(question, chunks, recency, sections)
    except Exception as error:  # noqa: BLE001 - fall back to retrieval order
        logger.warning(
            "reranking failed; keeping retrieval order",
            extra={"fields": {"error": str(error)[:200]}},
        )
        return chunks

    scores: dict[int, float] = {}
    for item in result.ranking:
        if 1 <= item.chunk_id <= len(chunks) and item.chunk_id not in scores:
            scores[item.chunk_id] = float(max(0, min(10, item.score)))

    if recency is not None:
        await _score_omitted(question, chunks, scores, recency, sections)

    # A chunk the model forgot to mention is treated as irrelevant, not lost.
    scored = [
        chunk.model_copy(update={"rerank_score": scores.get(index, 0.0)})
        for index, chunk in enumerate(chunks, start=1)
    ]
    # Stable sort: equal scores keep their retrieval order.
    return sorted(scored, key=lambda chunk: chunk.rerank_score or 0.0, reverse=True)


async def _score_omitted(
    question: str,
    chunks: list[RetrievedChunk],
    scores: dict[int, float],
    recency: RecencyContext,
    sections: Sequence[ContentSection],
) -> None:
    """
    Recency questions only: score the chunks the model left out of its ranking, in one
    small follow-up call. A recency question sends up to 30 candidates, and a model that
    skips one drops a dated item from the middle of a "latest" list (observed: one blog
    post in four runs). Every other question keeps "forgotten = irrelevant".
    """
    omitted = [index for index in range(1, len(chunks) + 1) if index not in scores]
    if not omitted:
        return
    try:
        result = await _score(question, [chunks[i - 1] for i in omitted], recency, sections)
    except Exception as error:  # noqa: BLE001 - the omitted chunks stay unscored
        logger.warning(
            "re-scoring omitted chunks failed", extra={"fields": {"error": str(error)[:200]}}
        )
        return
    for item in result.ranking:
        if 1 <= item.chunk_id <= len(omitted) and omitted[item.chunk_id - 1] not in scores:
            scores[omitted[item.chunk_id - 1]] = float(max(0, min(10, item.score)))
    logger.info("re-scored omitted chunks", extra={"fields": {"omitted": len(omitted)}})
