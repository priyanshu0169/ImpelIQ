"""
Generate evaluation test data from the knowledge base itself.

Writing 100 good test questions by hand is the most valuable and most skipped part
of building RAG. This bootstraps it: sample pages from the ingested corpus, ask an
LLM to write realistic questions about them (with structured output), and keep only
questions whose keywords really appear in the source text.

Generated tests are a *starting point*: read them, delete the silly ones, fix the
reference answers, and add the questions your real users ask.
"""

from __future__ import annotations

import random
from collections import defaultdict
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from shopsage.evaluation.test_data import TestQuestion
from shopsage.llm import structured, utility_llm
from shopsage.logging_setup import get_logger
from shopsage.site_profile import SiteProfile
from shopsage.vector_store import KnowledgeStore

logger = get_logger(__name__)

CATEGORIES = {
    "direct_fact": "a single fact stated on one page (who, what, when, where, how many)",
    "spanning": "needs information from two different pages combined",
    "list": "asks for a complete list or overview (all services, which industries ...)",
    "comparative": "compares two things the pages describe",
    "relationship": "how two things relate (which service is used for which industry ...)",
    "temporal": "about dates, sequence or what is latest",
}


class GeneratedTest(BaseModel):
    question: str = Field(description="A natural question a website visitor might ask")
    keywords: list[str] = Field(
        description="2-4 short exact words or names copied from the source text that any correct retrieval must contain"
    )
    reference_answer: str = Field(
        description="A complete, correct answer using only the source text"
    )
    category: str = Field(description=f"One of: {', '.join(CATEGORIES)}")
    source_numbers: list[int] = Field(
        description="The numbers of the sources the answer comes from"
    )


class GeneratedTests(BaseModel):
    tests: list[GeneratedTest]


async def generate_tests(
    store: KnowledgeStore, profile: SiteProfile, count: int = 40, per_call: int = 5, seed: int = 42
) -> list[TestQuestion]:
    # Group stored chunks by page, so the LLM sees coherent page text.
    pages: dict[str, dict] = defaultdict(
        lambda: {"title": "", "url": None, "type": "", "parts": []}
    )
    async for point in store.scroll_points(
        store.site_filter(profile.identity.site_id), payload=True
    ):
        payload = point.payload or {}
        page = pages[payload.get("document_id", "")]
        page.update(
            title=payload.get("title", ""),
            url=payload.get("url"),
            type=payload.get("content_type", ""),
        )
        page["parts"].append((payload.get("chunk_index", 0), payload.get("text", "")))
    usable = [p for p in pages.values() if p["url"] and p["type"] != "navigation"]
    if not usable:
        raise RuntimeError("The knowledge base is empty - run `shopsage ingest` first.")

    rng = random.Random(seed)
    tests: list[TestQuestion] = []
    calls = 0
    while len(tests) < count and calls < count:  # `calls` bound stops an endless loop
        calls += 1
        sample = rng.sample(usable, k=min(3, len(usable)))
        sources = []
        for number, page in enumerate(sample, start=1):
            text = "\n\n".join(part for _, part in sorted(page["parts"]))[:5000]
            sources.append(f"## SOURCE {number}: {page['title']} ({page['url']})\n{text}")
        categories = "\n".join(f"- {name}: {meaning}" for name, meaning in CATEGORIES.items())
        prompt = f"""
You are writing an evaluation set for the assistant on the {profile.identity.company_name} website.
Using ONLY the sources below, write {per_call} varied test questions a real visitor might ask.
Spread them across these categories:
{categories}

For each: the question, 2-4 keywords copied exactly from the source text, a complete reference
answer, the category, and which source numbers the answer comes from.

{chr(10).join(sources)}
"""
        try:
            result: GeneratedTests = await structured(utility_llm(), GeneratedTests).ainvoke(prompt)
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "test generation call failed", extra={"fields": {"error": str(error)[:200]}}
            )
            continue

        corpus = "\n".join(source.lower() for source in sources)
        for item in result.tests:
            # Keep only keywords that really occur in the sources (LLMs paraphrase).
            keywords = [
                k.strip() for k in item.keywords if k.strip() and k.strip().lower() in corpus
            ]
            if not keywords or not item.question.strip():
                continue
            urls = [sample[n - 1]["url"] for n in item.source_numbers if 1 <= n <= len(sample)]
            tests.append(
                TestQuestion(
                    question=item.question.strip(),
                    keywords=keywords,
                    reference_answer=item.reference_answer.strip(),
                    category=item.category if item.category in CATEGORIES else "direct_fact",
                    expected_urls=[_path_of(url) for url in urls],
                )
            )
        logger.info("generated tests", extra={"fields": {"total": len(tests), "target": count}})
    return tests[:count]


def _path_of(url: str) -> str:
    """'https://site.com/about-us/' -> '/about-us' (fragments match any host form)."""
    return urlparse(url).path.rstrip("/") or url
