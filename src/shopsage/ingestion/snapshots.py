"""
Crawl snapshots: a dated copy on disk of every page a crawl produced.

    crawl ──► snapshot (markdown + manifest.json) ──► chunk + embed ──► Qdrant

In the week-5 project the `knowledge-base/` folder IS the source of truth: people
write those markdown files. Here the website is the source of truth, so the folder
on disk is a *record of what the website said* on the day of each crawl. It lets you

  * rebuild Qdrant without re-crawling (new embedding model, new chunk size ...),
  * run evaluations against known content (`shopsage index --snapshot <id>`),
  * answer "what did the assistant know on that date?" when debugging an answer,
  * see what changed on the site between two crawls.

Layout - one folder per crawl, newest last when sorted by name:

    data/snapshots/<site_id>/
        2026-10-28T10-00-00Z/
            manifest.json                       every document's metadata + crawl stats
            <source_id>/<content_type>/<slug>.md  one readable file per document
        2026-10-29T10-00-00Z.partial/           a crawl still running (or one that crashed)

A snapshot is written into `<id>.partial/` and renamed only when the crawl
finished, so a half-written folder is never mistaken for a complete one.

The markdown files are for reading, not editing: each document's content hash is in
the manifest, and a file whose text no longer matches it is refused when indexing.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import AsyncIterator, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from shopsage.documents import Document, hash_content
from shopsage.logging_setup import get_logger
from shopsage.scraper import SourceStats

logger = get_logger(__name__)

MANIFEST = "manifest.json"
PARTIAL_SUFFIX = ".partial"
MANIFEST_VERSION = 1

# Names Windows refuses as file names, whatever the extension.
_RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10)}  # fmt: skip


# --- File names ------------------------------------------------------------------------


def document_slug(reference: str) -> str:
    """
    A readable, filesystem-safe file name (without extension) for a document.

        https://www.acme-learning.example/about-us/leadership/  ->  about-us_leadership
        https://www.acme-learning.example/                       ->  index
    """
    parts = urlsplit(reference)
    path = parts.path if parts.scheme else reference
    for extra in (parts.query, parts.fragment):
        if extra:
            path += "_" + extra
    slug = re.sub(r"[^a-z0-9_]+", "-", path.strip("/").lower().replace("/", "_"))
    slug = re.sub(r"-*_[-_]*", "_", slug).strip("-_")[:80].strip("-_") or "index"
    return f"_{slug}" if slug in _RESERVED_NAMES else slug


class _UniqueNames:
    """Hands out file names, adding the document id when two documents share a slug."""

    def __init__(self) -> None:
        self._taken: set[str] = set()

    def name(self, folder: str, document_id: str, reference: str) -> str:
        candidate = f"{folder}/{document_slug(reference)}.md"
        if candidate.lower() in self._taken:  # case-insensitive: Windows paths are
            candidate = f"{folder}/{document_slug(reference)}-{document_id[4:12]}.md"
        self._taken.add(candidate.lower())
        return candidate


# --- Writing ---------------------------------------------------------------------------


def _new_snapshot_id(site_folder: Path) -> str:
    base = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    # Two crawls in the same second (tests, a quick retry) get a numbered suffix,
    # always above the highest one on disk, so the newest snapshot always sorts last.
    same_second = [
        _order(p.name.removesuffix(PARTIAL_SUFFIX))
        for p in site_folder.iterdir()
        if p.name.startswith(base)
    ]
    if not same_second:
        return base
    return f"{base}-{max(number for _, number in same_second) + 1}"


def _order(snapshot_id: str) -> tuple[str, int]:
    """Sort key: '...00Z' < '...00Z-1' < '...00Z-2' < '...00Z-10'."""
    base, _, number = snapshot_id.partition("Z-")
    return (base, int(number)) if number.isdigit() else (snapshot_id.removesuffix("Z"), 0)


def _render(document: Document) -> str:
    """The markdown file: a small header for humans, then the text exactly as indexed."""
    header = {
        "title": document.title,
        "url": document.url or document.reference,
        "content_type": document.content_type,
        "retrieved_at": document.retrieved_at,
    }
    # json.dumps quotes every value, so a title containing ':' or '---' stays harmless.
    lines = [f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in header.items()]
    return "---\n" + "\n".join(lines) + "\n---\n\n" + document.text + "\n"


def _body(markdown: str) -> str:
    """The document text back out of a file written by `_render`."""
    if not markdown.startswith("---\n") or "\n---\n\n" not in markdown:
        raise ValueError("not a snapshot document (missing header)")
    return markdown.split("\n---\n\n", 1)[1].removesuffix("\n")


class SnapshotWriter:
    """
    Records documents into a new snapshot folder while they are being crawled.

        writer = SnapshotWriter.start(settings.snapshot_path, site_id)
        sources = [writer.record(crawler) for crawler in crawlers]
        ... iterate the sources (the ingestion pipeline does this) ...
        snapshot = writer.finish()
    """

    def __init__(self, site_folder: Path, snapshot_id: str, keep: int) -> None:
        self.site_folder = site_folder
        self.id = snapshot_id
        self.keep = keep
        self.folder = site_folder / (snapshot_id + PARTIAL_SUFFIX)
        self.folder.mkdir(parents=True)
        self._names = _UniqueNames()
        self._documents: list[dict] = []
        self._recorded: list[_RecordingSource] = []
        self.created_at = datetime.now(UTC).isoformat()

    @classmethod
    def start(cls, root: Path, site_id: str, keep: int = 10) -> SnapshotWriter:
        site_folder = root / site_id
        site_folder.mkdir(parents=True, exist_ok=True)
        return cls(site_folder, _new_snapshot_id(site_folder), keep)

    def record(self, source) -> _RecordingSource:
        """Wrap a crawler so every document it yields is also written to the snapshot."""
        wrapped = _RecordingSource(source, self)
        self._recorded.append(wrapped)
        return wrapped

    def add(self, document: Document) -> None:
        relative = self._names.name(
            f"{document.source_id}/{document.content_type}", document.id, document.reference
        )
        path = self.folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n": never let Windows turn "\n" into "\r\n" - the hash must round-trip.
        path.write_text(_render(document), encoding="utf-8", newline="\n")
        entry = document.model_dump(exclude={"text"})
        entry["path"] = relative
        self._documents.append(entry)

    def finish(self) -> Snapshot:
        """Write the manifest, mark the snapshot complete, and delete the oldest ones."""
        sources = {
            source.id: {"documents": source.documents, **asdict(source.stats())}
            for source in self._recorded
        }
        manifest = {
            "version": MANIFEST_VERSION,
            "id": self.id,
            "site_id": self.site_folder.name,
            "created_at": self.created_at,
            "finished_at": datetime.now(UTC).isoformat(),
            "sources": sources,
            "documents": self._documents,
        }
        (self.folder / MANIFEST).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
        )
        final = self.site_folder / self.id
        self.folder.rename(final)
        self.folder = final
        logger.info(
            "snapshot saved",
            extra={"fields": {"snapshot": self.id, "documents": len(self._documents)}},
        )
        remove_old_snapshots(self.site_folder, keep=self.keep, protect=self.id)
        return Snapshot(final, manifest)

    def abandon(self) -> None:
        """The crawl crashed: delete the half-written folder."""
        shutil.rmtree(self.folder, ignore_errors=True)


class _RecordingSource:
    """A content source that passes documents through, writing each one to the snapshot."""

    def __init__(self, source, writer: SnapshotWriter) -> None:
        self._source = source
        self._writer = writer
        self.id: str = source.id
        self.documents = 0

    async def fetch(self) -> AsyncIterator[Document]:
        async for document in self._source.fetch():
            self._writer.add(document)
            self.documents += 1
            yield document

    def stats(self) -> SourceStats:
        return self._source.stats()


def remove_old_snapshots(site_folder: Path, *, keep: int, protect: str = "") -> list[str]:
    """
    Keep the newest `keep` complete snapshots (0 = keep everything). Leftover
    `.partial` folders from crashed crawls are always removed.
    """
    removed = []
    for folder in site_folder.iterdir():
        if folder.is_dir() and folder.name.endswith(PARTIAL_SUFFIX):
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder.name)
    if keep > 0:
        complete = [s.id for s in list_snapshots(site_folder.parent, site_folder.name)]
        for snapshot_id in complete[:-keep]:
            if snapshot_id != protect:
                shutil.rmtree(site_folder / snapshot_id, ignore_errors=True)
                removed.append(snapshot_id)
    if removed:
        logger.info("old snapshots removed", extra={"fields": {"removed": removed}})
    return removed


# --- Reading ---------------------------------------------------------------------------


@dataclass
class Snapshot:
    """A complete snapshot on disk."""

    folder: Path
    manifest: dict = field(repr=False)

    @property
    def id(self) -> str:
        return self.manifest["id"]

    @property
    def document_count(self) -> int:
        return len(self.manifest["documents"])

    @property
    def failed(self) -> int:
        return sum(source.get("failed", 0) for source in self.manifest["sources"].values())

    def sources(self, source_id: str | None = None) -> list[SnapshotSource]:
        """One content source per crawled source - drop-in replacements for crawlers."""
        ids = list(self.manifest["sources"])
        if source_id is not None:
            if source_id not in ids:
                raise ValueError(
                    f"snapshot {self.id} has no source '{source_id}'; it has: {', '.join(ids)}"
                )
            ids = [source_id]
        return [SnapshotSource(self, sid) for sid in ids]

    def entries(self, source_id: str) -> list[dict]:
        return [d for d in self.manifest["documents"] if d["source_id"] == source_id]

    def read_document(self, entry: dict) -> Document:
        """Rebuild a Document from its manifest entry and markdown file."""
        markdown = (self.folder / entry["path"]).read_text(encoding="utf-8")
        text = _body(markdown)
        if hash_content(entry["title"], text) != entry["content_hash"]:
            raise ValueError(f"{entry['path']} was changed after the crawl (content hash differs)")
        fields = {key: value for key, value in entry.items() if key != "path"}
        return Document(**fields, text=text)


class SnapshotSource:
    """
    Replays one source of a snapshot. It looks like a crawler to the ingestion
    pipeline: `id`, `fetch()` and `stats()`.

    `stats().failed` includes the ORIGINAL crawl's failures, so indexing an
    incomplete crawl never prunes pages that were merely unreachable that day.
    """

    def __init__(self, snapshot: Snapshot, source_id: str) -> None:
        self.snapshot = snapshot
        self.id = source_id
        crawl = snapshot.manifest["sources"].get(source_id, {})
        self._stats = SourceStats(skipped=crawl.get("skipped", 0), failed=crawl.get("failed", 0))

    async def fetch(self) -> AsyncIterator[Document]:
        for entry in self.snapshot.entries(self.id):
            try:
                document = self.snapshot.read_document(entry)
            except (OSError, ValueError) as error:
                self._stats.failed += 1
                logger.warning(
                    "snapshot document unreadable",
                    extra={"fields": {"path": entry.get("path"), "error": str(error)}},
                )
                continue
            self._stats.emitted += 1
            yield document

    def stats(self) -> SourceStats:
        return SourceStats(**asdict(self._stats))


def list_snapshots(root: Path, site_id: str) -> list[Snapshot]:
    """Complete snapshots for a site, oldest first."""
    site_folder = root / site_id
    if not site_folder.is_dir():
        return []
    snapshots = []
    for folder in sorted(site_folder.iterdir(), key=lambda p: _order(p.name)):
        manifest_path = folder / MANIFEST
        if folder.name.endswith(PARTIAL_SUFFIX) or not manifest_path.is_file():
            continue
        snapshots.append(Snapshot(folder, json.loads(manifest_path.read_text(encoding="utf-8"))))
    return snapshots


def load_snapshot(root: Path, site_id: str, snapshot_id: str = "latest") -> Snapshot:
    snapshots = list_snapshots(root, site_id)
    if not snapshots:
        raise FileNotFoundError(
            f"No snapshots in {root / site_id}. Run `shopsage crawl` or `shopsage ingest` first."
        )
    if snapshot_id == "latest":
        return snapshots[-1]
    for snapshot in snapshots:
        if snapshot.id == snapshot_id:
            return snapshot
    raise FileNotFoundError(
        f"No snapshot '{snapshot_id}'. Available: {', '.join(s.id for s in snapshots)}"
    )


async def crawl_to_snapshot(crawlers: Iterable, writer: SnapshotWriter) -> Snapshot:
    """Crawl only - no LLM, no embeddings, no Qdrant. Safe to run while `serve` is up."""
    try:
        for crawler in crawlers:
            source = writer.record(crawler)
            async for _document in source.fetch():
                if source.documents % 25 == 0:
                    logger.info(
                        "progress",
                        extra={"fields": {"source": source.id, "documents": source.documents}},
                    )
    except BaseException:
        writer.abandon()
        raise
    return writer.finish()
