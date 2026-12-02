"""
Context compression: remove the parts of each chunk that don't help answer.

Website chunks are often long (up to ~2,400 characters) and only a couple of
sentences in each actually matter for a given question. Compression asks the LLM
to copy out just the relevant sentences - verbatim, never reworded - so the
answering model sees less noise and the prompt costs less.

Off by default (`retrieval.contextCompression`): it adds one LLM call per question.
Turn it on and compare in the evaluation dashboard before keeping it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from shopsage.llm import structured, utility_llm
from shopsage.logging_setup import get_logger
from shopsage.rag.models import RetrievedChunk

logger = get_logger(__name__)


class Extract(BaseModel):
    chunk_id: int
    relevant_text: str = Field(
        description="The sentences from this chunk that help answer the question, copied word for word. Empty if none."
    )


class Extracts(BaseModel):
    extracts: list[Extract]


async def compress(question: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    if not chunks:
        return chunks
    listing = "\n\n".join(
        f"# CHUNK ID: {index}\n{chunk.text}" for index, chunk in enumerate(chunks, start=1)
    )
    prompt = f"""
For each chunk below, copy out ONLY the sentences that help answer the question, word for word.
Keep names, numbers, links and list items exactly as written. If nothing in a chunk helps, return an
empty string for it.

Question: {question}

{listing}
"""
    try:
        result: Extracts = await structured(utility_llm(), Extracts).ainvoke(prompt)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "compression failed; using full chunks", extra={"fields": {"error": str(error)[:200]}}
        )
        return chunks

    extracts = {item.chunk_id: item.relevant_text.strip() for item in result.extracts}
    compressed: list[RetrievedChunk] = []
    for index, chunk in enumerate(chunks, start=1):
        text = extracts.get(index)
        if text is None:
            compressed.append(chunk)  # the model skipped it: keep it whole, to be safe
        elif text:
            compressed.append(chunk.model_copy(update={"text": text}))
        # an empty extract means "irrelevant": drop the chunk
    return compressed or chunks
