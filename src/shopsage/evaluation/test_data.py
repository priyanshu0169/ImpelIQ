# Adapted in part from Ed Donner's "LLM Engineering" course repository (week 5):
# the field descriptions of the test-question model. (c) 2024 Ed Donner, MIT License;
# see THIRD_PARTY_NOTICES.md.
"""
Evaluation test data, as validated Pydantic models (one JSON object per line).

    {"question": "...", "keywords": ["..."], "reference_answer": "...", "category": "direct_fact",
     "expected_urls": ["/about-us/leadership"], "unanswerable": false}

Two kinds of "ground truth" are supported, because each catches different failures:

* keywords      - words that must appear in the retrieved text (the week-5 approach).
                  Cheap to write; measures whether the *facts* were retrieved.
* expected_urls - URL fragments of the pages that answer the question (the original
                  project's golden set). Measures whether the right *pages* came back.

`unanswerable` questions have no answer on the website (pricing, other companies,
today's news). For those, the correct retrieval result is *nothing* - this is the
direct measure of how well the assistant resists making things up.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from shopsage.settings import PROJECT_ROOT

TEST_FILE = PROJECT_ROOT / "evaluation" / "tests.jsonl"
GOLDEN_FILE = PROJECT_ROOT / "config" / "golden-questions.json"


class TestQuestion(BaseModel):
    """A test question with its expected evidence and reference answer."""

    __test__ = False  # tell pytest this is not a test class despite its name

    question: str = Field(description="The question to ask the RAG system")
    keywords: list[str] = Field(
        default_factory=list, description="Words that must appear in the retrieved context"
    )
    reference_answer: str = Field(default="", description="What a correct answer says")
    category: str = Field(
        default="general", description="e.g. direct_fact, spanning, list, comparative, unanswerable"
    )
    expected_urls: list[str] = Field(
        default_factory=list, description="URL fragments of pages that answer it"
    )
    unanswerable: bool = Field(
        default=False, description="True if the website does not contain the answer"
    )


def load_tests(path: Path = TEST_FILE) -> list[TestQuestion]:
    """Load test questions from a JSONL file (blank lines and // comments are skipped)."""
    tests = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("//"):
                tests.append(TestQuestion.model_validate_json(line))
    return tests


def save_tests(tests: list[TestQuestion], path: Path = TEST_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for test in tests:
            handle.write(test.model_dump_json(exclude_defaults=False) + "\n")


def tests_from_golden_questions(path: Path = GOLDEN_FILE) -> list[TestQuestion]:
    """Convert the original project's golden-questions.json into TestQuestions."""
    with open(path, encoding="utf-8") as handle:
        golden = json.load(handle)
    tests = []
    for item in golden:
        unanswerable = bool(item.get("unanswerable"))
        tests.append(
            TestQuestion(
                question=item["question"],
                expected_urls=item.get("expectedUrls", []),
                unanswerable=unanswerable,
                category="unanswerable" if unanswerable else "golden",
                reference_answer=(
                    "The website does not contain this information; the assistant should say it "
                    "cannot answer and point to the contact page, without inventing anything."
                    if unanswerable
                    else ""
                ),
            )
        )
    return tests
