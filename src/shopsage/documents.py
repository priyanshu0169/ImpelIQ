"""
The canonical `Document`: the one shape every content source must produce.

The crawler produces Documents; the ingestion pipeline consumes them. Keeping the
contract here, in neither of them, means a new source (a PDF folder, a help-desk
export) is new code that touches neither.

Invariants worth knowing:

* `id` is *derived*, never supplied: a hash of site + source + reference. It is
  stable across runs, which turns re-ingestion into an update instead of a duplicate.
* `text` keeps headings as Markdown `## ` lines, so chunking can follow structure.
* `content_hash` covers title + text only. Not the crawl time, which changes on
  every run and would make every page look "changed".
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from shopsage.site_profile import CONTENT_TYPES, ContentType

# Scalars only: metadata travels into the vector database payload, where nested
# objects cannot be filtered on.
MetadataValue = str | int | float | bool


class Document(BaseModel):
    """One unit of ingestible content."""

    model_config = ConfigDict(frozen=True)

    id: str
    site_id: str
    source_id: str
    source_type: str
    content_type: ContentType
    reference: str  # source-scoped locator (a URL for a website)
    url: str | None = None  # a citable, customer-facing location, when one exists
    title: str
    text: str
    content_hash: str
    locale: str | None = None
    retrieved_at: str
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)


def create_document(
    *,
    site_id: str,
    source_id: str,
    source_type: str,
    reference: str,
    title: str,
    text: str,
    content_type: str = "page",
    url: str | None = None,
    locale: str | None = None,
    retrieved_at: str | None = None,
    metadata: dict | None = None,
) -> Document:
    """
    Build a Document. Every source goes through here so that ids, hashes and
    whitespace handling can never drift between sources.
    """
    site_id, source_id, reference = (
        _require(site_id, "site_id"),
        _require(source_id, "source_id"),
        _require(reference, "reference"),
    )
    clean_text = normalize_text(text)
    if not clean_text:
        raise ValueError(f"A document must have text (reference: {reference})")

    # An untitled document is still useful; a citation without a label is not.
    clean_title = normalize_line(title) or reference

    return Document(
        id=derive_document_id(site_id, source_id, reference),
        site_id=site_id,
        source_id=source_id,
        source_type=_require(source_type, "source_type"),
        content_type=content_type if content_type in CONTENT_TYPES else "page",
        reference=reference,
        url=url,
        title=clean_title,
        text=clean_text,
        content_hash=hash_content(clean_title, clean_text),
        locale=locale,
        retrieved_at=retrieved_at or datetime.now(UTC).isoformat(),
        metadata=_scalars_only(metadata or {}),
    )


def derive_document_id(site_id: str, source_id: str, reference: str) -> str:
    # The separator cannot appear in a slug, so ("a", "bc") and ("ab", "c") differ.
    digest = sha256(f"{site_id}\x00{source_id}\x00{reference}")
    return f"doc_{digest[:32]}"


def hash_content(title: str, text: str) -> str:
    combined = title + "\n\n" + text
    return f"sha256:{sha256(combined)}"


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# --- Text normalisation ----------------------------------------------------------------
#
# Every step stops *cosmetically* different text from looking different to the
# content hash. Without it, a page whose CDN swapped a normal space for a non-breaking
# one would be re-embedded (= paid for) on every ingestion run.

# Invisible characters that still change a hash (soft hyphen, zero-width chars, BOM).
_INVISIBLE = {0x00AD, 0x200B, 0x200C, 0x200D, 0xFEFF}
# Spaces a reader cannot tell apart from a normal space.
_SPACE_LIKE = [(0x00A0, 0x00A0), (0x1680, 0x1680), (0x2000, 0x200A), (0x202F, 0x202F),
               (0x205F, 0x205F), (0x3000, 0x3000)]  # fmt: skip


def _scrub_characters(value: str) -> str:
    kept = []
    for character in value:
        code = ord(character)
        if code in _INVISIBLE:
            continue
        # Drop control characters, but keep tab and newline: they carry structure.
        if (code < 0x20 and code not in (0x09, 0x0A)) or code == 0x7F:
            continue
        if any(low <= code <= high for low, high in _SPACE_LIKE):
            kept.append(" ")
        else:
            kept.append(character)
    return "".join(kept)


def normalize_text(value: str | None) -> str:
    """Canonical form: NFC unicode, clean spaces, at most one blank line in a row."""
    if not isinstance(value, str):
        return ""
    text = _scrub_characters(unicodedata.normalize("NFC", value))
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_line(value: str | None) -> str:
    """Like normalize_text, but forced onto one line (for titles)."""
    return re.sub(r"\n+", " ", normalize_text(value)).strip()


def _scalars_only(metadata: dict) -> dict[str, MetadataValue]:
    clean: dict[str, MetadataValue] = {}
    for key, value in metadata.items():
        if isinstance(value, bool | str | int) or (
            isinstance(value, float) and value == value and abs(value) != float("inf")
        ):
            clean[str(key)] = value
    return clean


def _require(value: str | None, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"A document requires {field}")
    return value.strip()
