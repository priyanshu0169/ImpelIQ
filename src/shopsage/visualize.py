"""
3D (and 2D) visualisation of the vector store.

Embeddings have ~1,500 dimensions, which no one can picture. t-SNE squeezes them
into 3 while trying to keep neighbours as neighbours: chunks that are close in
meaning should land close together on screen. (PCA is offered too: much faster,
but it only keeps the "widest" directions, so clusters overlap more.)

Colour = content type. Give a question and the plot also shows:
  * a big diamond where the *question* lands, and
  * rings around the chunks the retrieval pipeline actually picked for it,
which makes "why did it retrieve that?" a question you can look at.

Note: t-SNE positions are only meaningful relative to each other; the axes have no
units, and distances between far-apart clusters are not reliable.

t-SNE over ~3,000 chunks takes a while, so the admin dashboard passes a
`ProjectionCache`: the projection is computed once per (store contents, method,
dimensions) and re-used on every later draw. With a cache, a question is not
re-projected with the chunks (that would mean a new t-SNE); it is placed at the mean
position of its five most similar chunks - an approximation, and labelled as one.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from shopsage.llm import embeddings
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.vector_store import KnowledgeStore

COLOURS = {
    "page": "#2563eb",
    "guide": "#16a34a",
    "blog": "#dc2626",
    "policy": "#9333ea",
    "faq": "#ea580c",
    "navigation": "#0891b2",
    "other": "#6b7280",
}


def _reduce(vectors: np.ndarray, dimensions: int, method: str) -> np.ndarray:
    if method == "pca" or len(vectors) < 5:
        return PCA(n_components=dimensions, random_state=42).fit_transform(vectors)
    # Perplexity ~ "how many neighbours each point considers"; must be below the point count.
    perplexity = float(min(30, max(2, len(vectors) // 4)))
    return TSNE(
        n_components=dimensions, random_state=42, perplexity=perplexity, init="pca"
    ).fit_transform(vectors)


@dataclass
class Projection:
    """The stored chunks and their 2D/3D positions, computed once."""

    ids: list[str]
    payloads: list[dict]
    unit_vectors: np.ndarray  # L2-normalised, for nearest-neighbour placement of a question
    points: np.ndarray
    method: str
    dimensions: int
    seconds: float


@dataclass
class ProjectionCache:
    """Projections by (site, collection size, method, dimensions); in memory only."""

    items: dict[tuple, Projection] = field(default_factory=dict)
    last_hit: bool = False

    async def get(
        self, store: KnowledgeStore, site_id: str, method: str, dimensions: int, max_points: int
    ) -> Projection | None:
        # The point count is a cheap check that the store has not changed under us.
        count = await store.count(site_id)
        key = (site_id, count, method, dimensions, max_points)
        if key in self.items:
            self.last_hit = True
            return self.items[key]
        self.last_hit = False
        rows = await store.all_with_vectors(site_id, limit=max_points)
        if len(rows) < 3:
            return None
        started = time.perf_counter()
        vectors = np.array([vector for _, vector, _ in rows], dtype=float)
        points = _reduce(vectors, dimensions, method)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        projection = Projection(
            ids=[point_id for point_id, _, _ in rows],
            payloads=[payload for _, _, payload in rows],
            unit_vectors=vectors / np.where(norms == 0, 1, norms),
            points=points,
            method=method,
            dimensions=dimensions,
            seconds=time.perf_counter() - started,
        )
        self.items = {k: v for k, v in self.items.items() if k[1] == count}  # drop stale
        self.items[key] = projection
        return projection


def place_near_neighbours(projection: Projection, vector: list[float], k: int = 5) -> np.ndarray:
    """Approximate position of a new vector: the mean position of its k nearest chunks."""
    query = np.array(vector, dtype=float)
    norm = np.linalg.norm(query)
    similarity = projection.unit_vectors @ (query / (norm or 1))
    nearest = np.argsort(-similarity)[: min(k, len(similarity))]
    return projection.points[nearest].mean(axis=0, keepdims=True)


async def vector_figure(
    store: KnowledgeStore,
    site_id: str,
    *,
    dimensions: int = 3,
    method: str = "tsne",
    question: str | None = None,
    retriever: AdvancedRetriever | None = None,
    max_points: int = 3000,
    cache: ProjectionCache | None = None,
) -> go.Figure:
    if cache is not None:
        return await _cached_vector_figure(
            store, site_id, cache, dimensions, method, question, retriever, max_points
        )
    rows = await store.all_with_vectors(site_id, limit=max_points)
    if len(rows) < 3:
        figure = go.Figure()
        figure.update_layout(title="Not enough vectors to plot - run `shopsage ingest` first")
        return figure

    ids = [point_id for point_id, _, _ in rows]
    vectors = [vector for _, vector, _ in rows]
    payloads = [payload for _, _, payload in rows]

    # Add the question as one extra point, reduced together with the chunks.
    picked: set[str] = set()
    if question:
        vectors.append(await embeddings().aembed_query(question))
        if retriever is not None:
            result = await retriever.retrieve(question)
            picked = {chunk.id for chunk in result.chunks}

    reduced = _reduce(np.array(vectors), dimensions, method)
    return _figure(
        reduced[: len(rows)],
        reduced[len(rows) :] if question else None,
        ids,
        payloads,
        picked,
        question,
        dimensions,
        f"{len(rows):,} chunks - {method.upper()} {dimensions}D projection of the vector store",
    )


async def _cached_vector_figure(
    store, site_id, cache, dimensions, method, question, retriever, max_points
) -> go.Figure:
    projection = await cache.get(store, site_id, method, dimensions, max_points)
    if projection is None:
        figure = go.Figure()
        figure.update_layout(title="Not enough vectors to plot - run `shopsage ingest` first")
        return figure
    picked: set[str] = set()
    question_point = None
    if question:
        question_point = place_near_neighbours(
            projection, await embeddings().aembed_query(question)
        )
        if retriever is not None:
            result = await retriever.retrieve(question)
            picked = {chunk.id for chunk in result.chunks}
    source = "cached" if cache.last_hit else f"computed in {projection.seconds:.1f} s"
    title = (
        f"{len(projection.ids):,} chunks - {method.upper()} {dimensions}D projection ({source})"
        + (" - question position is approximate" if question else "")
    )
    return _figure(
        projection.points,
        question_point,
        projection.ids,
        projection.payloads,
        picked,
        question,
        dimensions,
        title,
    )


def _figure(
    chunk_points: np.ndarray,
    question_points: np.ndarray | None,
    ids: list[str],
    payloads: list[dict],
    picked: set[str],
    question: str | None,
    dimensions: int,
    title: str,
) -> go.Figure:

    def hover(payload: dict) -> str:
        label = " > ".join(p for p in (payload.get("title"), payload.get("heading_path")) if p)
        text = (payload.get("text") or "")[:160].replace("\n", " ")
        return f"<b>{payload.get('content_type')}</b> | {label}<br>{payload.get('url') or ''}<br>{text}..."

    def scatter(points: np.ndarray, **kwargs) -> go.Scatter3d | go.Scatter:
        if dimensions == 3:
            return go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], **kwargs)
        return go.Scatter(x=points[:, 0], y=points[:, 1], **kwargs)

    figure = go.Figure()
    # One trace per content type, so the legend can toggle types on and off.
    for content_type, colour in COLOURS.items():
        indexes = [i for i, p in enumerate(payloads) if p.get("content_type") == content_type]
        if not indexes:
            continue
        figure.add_trace(
            scatter(
                chunk_points[indexes],
                mode="markers",
                name=f"{content_type} ({len(indexes)})",
                marker={"size": 4 if dimensions == 3 else 6, "color": colour, "opacity": 0.75},
                text=[hover(payloads[i]) for i in indexes],
                hoverinfo="text",
            )
        )

    if picked:
        indexes = [i for i, point_id in enumerate(ids) if point_id in picked]
        figure.add_trace(
            scatter(
                chunk_points[indexes],
                mode="markers",
                name="retrieved for question",
                marker={
                    "size": 9 if dimensions == 3 else 13,
                    "color": "rgba(0,0,0,0)",
                    "line": {"color": "#f59e0b", "width": 3},
                },
                text=[hover(payloads[i]) for i in indexes],
                hoverinfo="text",
            )
        )
    if question and question_points is not None:
        figure.add_trace(
            scatter(
                question_points,
                mode="markers",
                name="question",
                marker={
                    "size": 10 if dimensions == 3 else 16,
                    "color": "#f59e0b",
                    "symbol": "diamond",
                },
                text=[f"<b>Question</b><br>{question}"],
                hoverinfo="text",
            )
        )

    figure.update_layout(
        title=title,
        height=720,
        margin={"r": 10, "b": 10, "l": 10, "t": 50},
        legend={"itemsizing": "constant"},
    )
    if dimensions == 3:
        figure.update_layout(scene={"xaxis_title": "x", "yaxis_title": "y", "zaxis_title": "z"})
    return figure
