"""
Crawl snapshots on their own (no Qdrant, no models): file names, the markdown round
trip, crashed crawls, and how many snapshots are kept.
"""

from __future__ import annotations

import pytest

from shopsage.documents import create_document
from shopsage.ingestion.snapshots import (
    SnapshotWriter,
    crawl_to_snapshot,
    document_slug,
    list_snapshots,
    load_snapshot,
)
from shopsage.scraper import SourceStats


class FakeSource:
    """Looks like a crawler: id, fetch(), stats()."""

    def __init__(self, pages: dict[str, str], *, fail_after: int | None = None, failed: int = 0):
        self.id = "web"
        self.pages = pages
        self.fail_after = fail_after
        self.failed = failed

    async def fetch(self):
        for number, (url, text) in enumerate(self.pages.items()):
            if self.fail_after is not None and number == self.fail_after:
                raise RuntimeError("site went down")
            yield create_document(
                site_id="acme",
                source_id=self.id,
                source_type="website",
                reference=url,
                url=url,
                title=f"Title: {url} ---",
                text=text,
            )

    def stats(self) -> SourceStats:
        return SourceStats(emitted=len(self.pages), failed=self.failed)


PAGES = {
    "https://acme.test/": "# Acme\n\nWelcome.",
    "https://acme.test/about-us/team/": "## Team\n\nJane - founder.\n\n---\n\nTrailing rule.",
    "https://acme.test/About-Us/Team": "Same slug, different page.",
    "https://acme.test/search?q=x": "Query page.",
}


@pytest.mark.parametrize(
    ("reference", "slug"),
    [
        ("https://acme.test/", "index"),
        ("https://acme.test/about-us/leadership/", "about-us_leadership"),
        ("https://acme.test/search?q=cloud", "search_q-cloud"),
        ("https://acme.test#navigation/header/main-menu", "navigation_header_main-menu"),
        ("https://acme.test/con", "_con"),  # a reserved file name on Windows
    ],
)
def test_document_slug(reference, slug):
    assert document_slug(reference) == slug


async def test_snapshot_round_trips_documents_exactly(tmp_path):
    originals = [d async for d in FakeSource(PAGES).fetch()]
    snapshot = await crawl_to_snapshot([FakeSource(PAGES)], SnapshotWriter.start(tmp_path, "acme"))

    # Readable files laid out by source and content type; colliding slugs stay apart.
    files = sorted(p.relative_to(snapshot.folder).as_posix() for p in snapshot.folder.rglob("*.md"))
    assert files[0] == "web/page/about-us_team-" + originals[2].id[4:12] + ".md"
    assert "web/page/about-us_team.md" in files and "web/page/index.md" in files
    assert len(files) == len(PAGES)

    replayed = [d async for d in load_snapshot(tmp_path, "acme").sources()[0].fetch()]

    # Same ids, text and content hashes -> indexing a snapshot is a no-op for unchanged
    # pages. (`originals` came from a second crawl, so only the crawl time differs.)
    def fields(document):
        return document.model_dump(exclude={"retrieved_at"})

    assert [fields(d) for d in replayed] == [fields(d) for d in originals]


async def test_edited_snapshot_file_is_refused_and_counted_as_failure(tmp_path):
    snapshot = await crawl_to_snapshot([FakeSource(PAGES)], SnapshotWriter.start(tmp_path, "acme"))
    edited = snapshot.folder / "web" / "page" / "index.md"
    edited.write_text(edited.read_text(encoding="utf-8") + "extra\n", encoding="utf-8")

    source = snapshot.sources()[0]
    replayed = [d async for d in source.fetch()]
    assert len(replayed) == len(PAGES) - 1
    assert source.stats().failed == 1


async def test_crawl_failures_are_carried_into_the_snapshot(tmp_path):
    # An incomplete crawl must still block pruning when it is indexed later.
    snapshot = await crawl_to_snapshot(
        [FakeSource(PAGES, failed=2)], SnapshotWriter.start(tmp_path, "acme")
    )
    assert snapshot.failed == 2
    assert load_snapshot(tmp_path, "acme").sources()[0].stats().failed == 2


async def test_crashed_crawl_leaves_nothing_behind(tmp_path):
    writer = SnapshotWriter.start(tmp_path, "acme")
    with pytest.raises(RuntimeError):
        await crawl_to_snapshot([FakeSource(PAGES, fail_after=2)], writer)
    assert list_snapshots(tmp_path, "acme") == []
    assert list((tmp_path / "acme").iterdir()) == []
    with pytest.raises(FileNotFoundError):
        load_snapshot(tmp_path, "acme")


async def test_only_the_newest_snapshots_are_kept(tmp_path):
    ids = []
    for _ in range(4):
        writer = SnapshotWriter.start(tmp_path, "acme", keep=2)
        ids.append((await crawl_to_snapshot([FakeSource(PAGES)], writer)).id)
    assert len(set(ids)) == 4  # same-second crawls still get distinct ids
    assert [s.id for s in list_snapshots(tmp_path, "acme")] == ids[-2:]
    assert load_snapshot(tmp_path, "acme").id == ids[-1]
    assert load_snapshot(tmp_path, "acme", ids[-2]).id == ids[-2]
