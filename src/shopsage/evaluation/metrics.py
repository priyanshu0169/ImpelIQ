"""
Retrieval metrics - pure functions, no LLM, fully deterministic.

Each metric looks at a ranked list of retrieved chunks and asks "where did the
relevant ones end up?":

MRR - Mean Reciprocal Rank
    1 / (rank of the first relevant chunk). Relevant at rank 1 -> 1.0, at rank 2
    -> 0.5, at rank 4 -> 0.25, never -> 0. Rewards getting *something* right early.

nDCG - normalised Discounted Cumulative Gain
    Every relevant chunk earns 1 / log2(rank + 1) - credit that shrinks the further
    down it appears. Dividing by the best possible score for the same chunks
    ("ideal" order) gives a 0..1 number. Rewards putting *all* relevant chunks early.

Keyword coverage - what percentage of the expected keywords appear anywhere in the
    top-k at all (a recall measure: was the information retrieved?).

Hit rate (recall@k) - was at least one expected page retrieved?
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from shopsage.rag.models import RetrievedChunk

Relevance = Callable[[RetrievedChunk], bool]


def reciprocal_rank(chunks: Sequence[RetrievedChunk], is_relevant: Relevance) -> float:
    for rank, chunk in enumerate(chunks, start=1):
        if is_relevant(chunk):
            return 1.0 / rank
    return 0.0


def dcg(relevances: Sequence[int]) -> float:
    # rank 1 is index 0, and its discount is log2(1 + 1) = 1, hence "index + 2".
    return sum(relevance / math.log2(index + 2) for index, relevance in enumerate(relevances))


def ndcg(chunks: Sequence[RetrievedChunk], is_relevant: Relevance, k: int) -> float:
    relevances = [1 if is_relevant(chunk) else 0 for chunk in chunks[:k]]
    ideal = dcg(sorted(relevances, reverse=True))
    return dcg(relevances) / ideal if ideal > 0 else 0.0


def keyword_matcher(keyword: str) -> Relevance:
    """A chunk is relevant to a keyword if it contains it (case-insensitive)."""
    needle = keyword.lower()
    return lambda chunk: needle in chunk.searchable_text.lower()


def url_matcher(expected_urls: Sequence[str]) -> Relevance:
    """
    A chunk is relevant if its page URL contains an expected fragment - or, for
    navigation chunks (which have no URL of their own), if it *links* to one.
    """

    def matches(chunk: RetrievedChunk) -> bool:
        if url_matches(chunk.url, expected_urls):
            return True
        text = chunk.text.lower() if chunk.content_type == "navigation" else ""
        return any(fragment in text for fragment in _fragments(expected_urls))

    return matches


def url_matches(url: str | None, expected_urls: Sequence[str]) -> bool:
    """Does this URL contain one of the expected fragments? (Also used for citations.)"""
    url = (url or "").lower()
    return bool(url) and any(fragment in url for fragment in _fragments(expected_urls))


def _fragments(expected_urls: Sequence[str]) -> list[str]:
    return [fragment.lower().rstrip("/") for fragment in expected_urls if fragment]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile: p50 is the median, p90 what 1 in 10 requests exceed."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return float(ordered[rank - 1])
