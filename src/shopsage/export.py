"""
Export the knowledge base - the chunks actually stored in Qdrant - as markdown files.

Qdrant keeps each chunk's text in its payload, but inside a binary database file. This
writes them out so you can read exactly what retrieval sees, laid out like the week-5
`knowledge-base/` folder (one folder per content type, one file per page):

    data/export/
        page/about-us_leadership.md       every chunk of that page, in order
        policy/privacy-policy.md
        navigation/navigation_header_main-menu.md
        chunks.jsonl                      the same chunks, one JSON object per line

The export is read-only for Qdrant and is rebuilt from scratch on every run. It is a
view of the database, not an input to it: edit the website (or the site profile),
not these files.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from shopsage.ingestion.snapshots import document_slug
from shopsage.vector_store import KnowledgeStore

# Marks a folder as ours, so an export never wipes a folder it did not create.
MARKER = ".shopsage-export"


def _prepare(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        if not (output / MARKER).exists():
            raise FileExistsError(
                f"{output} is not empty and was not created by `shopsage export`; "
                "choose another --output folder"
            )
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / MARKER).write_text(
        "Created by `shopsage export`; safe to delete.\n", encoding="utf-8"
    )


def _render(chunks: list[dict]) -> str:
    first = chunks[0]
    lines = [
        f"# {first.get('title') or first.get('url')}",
        "",
        f"- URL: {first.get('url') or '(none)'}",
        f"- Content type: {first.get('content_type')}",
        f"- Document id: {first.get('document_id')}",
        f"- Chunks: {len(chunks)}",
        f"- Ingested at: {first.get('ingested_at')}",
    ]
    for chunk in chunks:
        lines += ["", "---", "", f"## Chunk {chunk.get('chunk_index')}"]
        if chunk.get("heading_path"):
            lines.append(f"*Section:* {chunk['heading_path']}  ")
        if chunk.get("headline"):
            lines.append(f"*Headline:* {chunk['headline']}  ")
        if chunk.get("summary"):
            lines.append(f"*Summary:* {chunk['summary']}")
        lines += ["", chunk.get("text") or ""]
    return "\n".join(lines) + "\n"


async def export_chunks(store: KnowledgeStore, site_id: str, output: Path) -> dict:
    """Write every chunk of the site to `output`; returns counts for the CLI to print."""
    documents: dict[str, list[dict]] = defaultdict(list)
    async for point in store.scroll_points(store.site_filter(site_id), payload=True):
        payload = dict(point.payload or {})
        payload["point_id"] = str(point.id)
        documents[payload.get("document_id") or str(point.id)].append(payload)

    _prepare(output)
    taken: set[str] = set()
    per_type: dict[str, int] = defaultdict(int)
    with (output / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as jsonl:
        for document_id, chunks in sorted(
            documents.items(), key=lambda item: item[1][0].get("url") or item[0]
        ):
            chunks.sort(key=lambda c: c.get("chunk_index", 0))
            content_type = chunks[0].get("content_type") or "page"
            # Named after the URL; documents without one (menus) after their title;
            # the id is only the last resort when two names would collide.
            url = chunks[0].get("url")
            title = re.sub(r"[^a-z0-9]+", "-", (chunks[0].get("title") or "").lower()).strip("-")
            name = f"{content_type}/{document_slug(url) if url else title[:60] or document_id}"
            if name.lower() in taken:
                name += f"-{document_id[4:12]}"
            taken.add(name.lower())

            path = output / f"{name}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_render(chunks), encoding="utf-8", newline="\n")
            for chunk in chunks:
                jsonl.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            per_type[content_type] += len(chunks)

    return {
        "output": str(output),
        "documents": len(documents),
        "chunks": sum(per_type.values()),
        "chunks_per_type": dict(sorted(per_type.items())),
    }
