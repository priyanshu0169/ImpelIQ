"""
Checking a test set against the knowledge base, before trusting any score it produces.

A metric is only as good as its ground truth. Three mistakes make a test lie:

* an expected URL or keyword that is not in the knowledge base at all - the test
  can never pass, and its failure says nothing about retrieval;
* an expected URL fragment that matches most of the corpus (e.g. "acme-learning.example/")
  - the test can never FAIL, so it inflates the pass rate;
* a keyword that sits in a large share of all chunks (boilerplate) - finding it
  proves nothing.

`check_tests` runs every test's expectations against the stored chunks, using the
exact matching rules the metrics use (`url_matcher`, `keyword_matcher`). No LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shopsage.evaluation.metrics import keyword_matcher, url_matcher
from shopsage.evaluation.test_data import TestQuestion
from shopsage.rag.models import RetrievedChunk
from shopsage.vector_store import KnowledgeStore

# Above these shares of the corpus, an expectation is too common to measure anything.
MAX_URL_SHARE = 0.25
MAX_KEYWORD_SHARE = 0.20


@dataclass
class CheckReport:
    chunks: int = 0
    errors: list[str] = field(default_factory=list)  # the test is wrong: fix before use
    warnings: list[str] = field(default_factory=list)  # the test is weak: worth a look

    @property
    def ok(self) -> bool:
        return not self.errors


async def load_chunks(store: KnowledgeStore, site_id: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk.from_payload(str(point.id), 0.0, point.payload or {}, "")
        async for point in store.scroll_points(store.site_filter(site_id), payload=True)
    ]


def check_tests(tests: list[TestQuestion], chunks: list[RetrievedChunk]) -> CheckReport:
    report = CheckReport(chunks=len(chunks))
    seen: set[str] = set()
    for number, test in enumerate(tests):
        name = f"#{number} {test.question!r}"
        if test.question.strip().lower() in seen:
            report.errors.append(f"{name}: duplicate question")
        seen.add(test.question.strip().lower())

        if test.unanswerable:
            if test.keywords or test.expected_urls:
                report.errors.append(f"{name}: unanswerable tests must not expect URLs/keywords")
            continue
        if not test.keywords and not test.expected_urls:
            report.warnings.append(f"{name}: no expected URLs or keywords - retrieval can't fail")
        if not test.reference_answer:
            report.warnings.append(
                f"{name}: no reference answer - the judge has nothing to compare"
            )

        # Each URL fragment on its own: one fragment matching everything makes the test pass always.
        relevant: list[RetrievedChunk] = []
        for fragment in test.expected_urls:
            matching = [c for c in chunks if url_matcher([fragment])(c)]
            relevant += matching
            if not matching:
                report.errors.append(
                    f"{name}: expected URL {fragment!r} is not in the knowledge base"
                )
            elif len(matching) / max(len(chunks), 1) > MAX_URL_SHARE:
                report.errors.append(
                    f"{name}: expected URL {fragment!r} matches {len(matching)} of "
                    f"{len(chunks)} chunks - the test can never fail"
                )

        for keyword in test.keywords:
            match = keyword_matcher(keyword)
            anywhere = sum(1 for c in chunks if match(c))
            if anywhere == 0:
                report.errors.append(f"{name}: keyword {keyword!r} is not in the knowledge base")
                continue
            # The fact should be on a page the test expects, not just somewhere.
            if relevant and not any(match(c) for c in relevant):
                report.errors.append(f"{name}: keyword {keyword!r} is not on any expected page")
            if anywhere / max(len(chunks), 1) > MAX_KEYWORD_SHARE:
                report.warnings.append(
                    f"{name}: keyword {keyword!r} is in {anywhere} of {len(chunks)} chunks - weak evidence"
                )
    return report
