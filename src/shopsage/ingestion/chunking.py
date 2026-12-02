"""
Structure-aware chunking: split a document the way a human editor would.

Order of preference for where to cut:
  1. at a heading (level <= split_on_heading_level)
  2. at a paragraph boundary, when the chunk would grow too big
  3. at a sentence boundary, for a paragraph that is too big on its own
  4. at an arbitrary character, only for a single gigantic "sentence"

Why not a fixed character count? Because FAQ and policy content is written in
self-contained sections, and a blind split cuts answers in half - the classic
failure is a returns policy whose chunk has the conditions but not the time limit.

Overlap: the tail of each chunk (by whole sentences) is carried into the next, so
an answer that straddles a boundary still appears whole in one chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from shopsage.documents import Document
from shopsage.site_profile import Ingestion

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
# A sentence ends at . ! or ? (optionally followed by a closing quote/bracket) + space.
# Two fixed-width lookbehinds, because Python does not allow variable-width ones.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][)\"'”’])\s+")


class Chunk(BaseModel):
    """One retrievable piece of a document."""

    index: int
    body: str  # the original text of this piece, exactly as in the document
    heading_path: list[str] = Field(default_factory=list)
    # Written by an LLM in the `contextual` and `llm` strategies (empty otherwise).
    headline: str = ""
    summary: str = ""

    def embedding_text(self, document: Document) -> str:
        """
        The text that gets embedded (and keyword-indexed).

        Like the week-5 "pro" implementation, a chunk is searched by its headline and
        summary as well as its own words. The summary situates the chunk in its
        document ("This section of the Leadership page describes the CFO..."), which
        is what lets a query match a chunk whose own text never names the subject.
        """
        parts = [heading_trail(document.title, self.heading_path)]
        if self.headline:
            parts.append(self.headline)
        if self.summary:
            parts.append(self.summary)
        parts.append(self.body)
        return "\n\n".join(part for part in parts if part)


def heading_trail(title: str, heading_path: list[str]) -> str:
    """'Page title > Section > Subsection', without repeats."""
    trail: list[str] = []
    for part in [title, *heading_path]:
        if part and part not in trail:
            trail.append(part)
    return " > ".join(trail)


# --- Splitting helpers -------------------------------------------------------------------


@dataclass
class _Block:
    kind: str  # "heading" or "text"
    level: int
    text: str


def parse_blocks(text: str) -> list[_Block]:
    """Turn document text into a list of headings and paragraphs."""
    blocks: list[_Block] = []
    pending: list[str] = []

    def flush() -> None:
        joined = "\n".join(pending).strip()
        if joined:
            blocks.append(_Block("text", 0, joined))
        pending.clear()

    for line in text.split("\n"):
        heading = _HEADING.match(line)
        if heading:
            flush()
            blocks.append(_Block("heading", len(heading.group(1)), heading.group(2).strip()))
        elif not line.strip():
            flush()  # a blank line ends a paragraph
        else:
            pending.append(line)
    flush()
    return blocks


def split_oversized(text: str, max_characters: int) -> list[str]:
    """Split a paragraph that is too long: by sentences first, then by characters."""
    if len(text) <= max_characters:
        return [text]

    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        if current and len(current) + 1 + len(sentence) > max_characters:
            pieces.append(current)
            current = ""
        current = sentence if not current else f"{current} {sentence}"
    if current:
        pieces.append(current)

    # A single "sentence" longer than the limit (e.g. a huge list) gets a hard cut.
    hard: list[str] = []
    for piece in pieces:
        hard.extend(piece[i : i + max_characters] for i in range(0, len(piece), max_characters))
    return hard


def tail_overlap(text: str, overlap_characters: int) -> str:
    """The last ~overlap_characters of text, starting at a sentence boundary if possible."""
    if overlap_characters <= 0 or len(text) <= overlap_characters:
        return ""
    tail = text[-overlap_characters:]
    boundary = _SENTENCE_END.search(tail)
    return tail[boundary.end() :].lstrip() if boundary else tail.lstrip()


@dataclass
class _Accumulator:
    """Collects pieces into chunks, cutting when a chunk would exceed the limit."""

    settings: Ingestion
    completed: list[tuple[str, list[str]]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    heading_path: list[str] = field(default_factory=list)
    carried_only: bool = False  # True when `lines` holds nothing but overlap

    def length(self) -> int:
        return len("\n\n".join(self.lines))

    def cut(self) -> None:
        body = "\n\n".join(self.lines).strip()
        if not body:
            self.lines, self.carried_only = [], False
            return
        self.completed.append((body, self.heading_path))
        overlap = tail_overlap(body, self.settings.overlap_characters)
        self.lines = [overlap] if overlap else []
        self.carried_only = bool(self.lines)

    def append(self, piece: str, path: list[str]) -> None:
        if self.length() + len(piece) > self.settings.max_chunk_characters:
            self.cut()
        # A chunk's heading path is the path where its *own* content starts,
        # not where the carried-over overlap came from.
        if not self.lines or self.carried_only:
            self.heading_path = list(path)
            self.carried_only = False
        self.lines.append(piece)


def chunk_document(document: Document, settings: Ingestion) -> list[Chunk]:
    """Split a document into chunks, following its heading structure."""
    accumulator = _Accumulator(settings)
    trail: list[tuple[int, str]] = []  # the current stack of (level, heading)

    for block in parse_blocks(document.text):
        if block.kind == "heading":
            if block.level <= settings.split_on_heading_level:
                accumulator.cut()
            # Leave any deeper-or-equal headings, then enter this one.
            while trail and trail[-1][0] >= block.level:
                trail.pop()
            trail.append((block.level, block.text))
            path = [text for _, text in trail]
            accumulator.append(f"{'#' * block.level} {block.text}", path)
            continue

        path = [text for _, text in trail]
        for piece in split_oversized(block.text, settings.max_chunk_characters):
            accumulator.append(piece, path)

    accumulator.cut()
    entries = _merge_runt(accumulator.completed, settings)
    return [
        Chunk(index=index, body=body, heading_path=path)
        for index, (body, path) in enumerate(entries)
    ]


def _merge_runt(
    chunks: list[tuple[str, list[str]]], settings: Ingestion
) -> list[tuple[str, list[str]]]:
    """A tiny final chunk (e.g. a footer line) is merged into the one before it."""
    if len(chunks) < 2:
        return chunks
    last_body, _ = chunks[-1]
    if len(last_body) >= settings.min_chunk_characters:
        return chunks
    previous_body, previous_path = chunks[-2]
    merged = f"{previous_body}\n\n{last_body}"
    if len(merged) > settings.max_chunk_characters:
        return chunks
    return [*chunks[:-2], (merged, previous_path)]
