"""
Shared test setup: everything runs offline.

* Environment variables point Qdrant at a temporary folder and history at memory.
* `fake_models` replaces the LLM and embedding models with deterministic fakes:
    - FakeChatModel: a real LangChain chat model whose replies we script, including
      structured (Pydantic) outputs for the planner, reranker, enrichment and judge;
    - BagOfWordsEmbeddings: hashes words into a small vector, so texts sharing words
      really are "similar" - enough for retrieval tests to be meaningful.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Callable
from typing import Any

import pytest

# Must be set before shopsage.settings is first used. Real environment variables
# override the developer's .env, so these keep tests independent of local config
# (e.g. a QDRANT_URL left over from the Docker setup).
os.environ.update(
    {
        "APP_ENV": "test",
        "QDRANT_URL": "",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "fake-model",
        "CONVERSATION_STORE": "memory",
        "ADMIN_ENABLED": "false",
        "METRICS_ENABLED": "false",
        "RATE_LIMIT_ENABLED": "true",
        "EMBEDDING_DIMENSIONS": "64",
        "LOG_LEVEL": "WARNING",
    }
)

from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

import shopsage.llm as llm_module  # noqa: E402
from shopsage.evaluation.evaluator import AnswerEval  # noqa: E402
from shopsage.ingestion.llm_chunking import ChunkContext, ChunkContexts  # noqa: E402
from shopsage.rag.query_planner import QueryPlan  # noqa: E402
from shopsage.rag.reranker import ChunkRelevance, RerankResult  # noqa: E402
from shopsage.settings import get_settings  # noqa: E402

_WORD = re.compile(r"[a-z0-9]+")


def _prompt_text(value: Any) -> str:
    """Flatten whatever a runnable was invoked with into plain text."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, BaseMessage):
                parts.append(str(item.content))
            elif isinstance(item, tuple):
                parts.append(str(item[1]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(value)


def _between(text: str, start: str, end: str = "\n\n") -> str:
    if start not in text:
        return ""
    tail = text.split(start, 1)[1].lstrip("\n")
    return tail.split(end, 1)[0].strip()


def default_structured(schema: type, prompt: str):
    """Plausible structured replies for every schema the pipeline uses."""
    if schema is QueryPlan:
        question = _between(prompt, "The user's latest message:") or "question"
        return QueryPlan(standalone_question=question, search_queries=[question], content_types=[])
    if schema is RerankResult:
        # Score each chunk by how many question words it shares (a crude but honest reranker).
        question = set(_WORD.findall(_between(prompt, "Question:", "\n").lower()))
        blocks = re.split(r"# CHUNK ID: (\d+)", prompt)[1:]
        ranking = []
        for chunk_id, body in zip(blocks[::2], blocks[1::2], strict=False):
            overlap = len(question & set(_WORD.findall(body.lower())))
            ranking.append(ChunkRelevance(chunk_id=int(chunk_id), score=min(10, overlap * 3)))
        return RerankResult(ranking=sorted(ranking, key=lambda r: -r.score))
    if schema is ChunkContexts:
        ids = [int(i) for i in re.findall(r"# CHUNK ID: (\d+)", prompt)]
        return ChunkContexts(
            chunks=[
                ChunkContext(chunk_id=i, headline=f"Headline {i}", summary="A summary.")
                for i in ids
            ]
        )
    if schema is AnswerEval:
        return AnswerEval(
            feedback="Looks right.", accuracy=4, completeness=4, relevance=5, groundedness=5
        )
    raise AssertionError(f"no fake structured reply for {schema}")


class FakeChatModel(BaseChatModel):
    """A LangChain chat model with scripted answers (no network)."""

    reply: Callable[[str], str] = lambda prompt: "Fake answer based on the context."  # noqa: E731
    structured_reply: Callable[[type, str], Any] = default_structured
    model_name: str = "fake-model"
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = _prompt_text(messages)
        self.calls.append(("chat", prompt))
        message = AIMessage(content=self.reply(prompt), response_metadata={"finish_reason": "stop"})
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(self, schema, **kwargs):
        def respond(value):
            prompt = _prompt_text(value)
            self.calls.append((schema.__name__, prompt))
            return self.structured_reply(schema, prompt)

        return RunnableLambda(respond)


class BagOfWordsEmbeddings(Embeddings):
    """Each word adds 1 to a hashed slot; vectors are L2-normalised (cosine-ready)."""

    def __init__(self, size: int = 64) -> None:
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in _WORD.findall(text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def fake_models(monkeypatch):
    """Swap the real models for fakes; returns the fake chat model to inspect/script."""
    fake = FakeChatModel(calls=[])
    monkeypatch.setattr(llm_module, "chat_model", lambda *args, **kwargs: fake)
    embedder = BagOfWordsEmbeddings(64)
    llm_module.embeddings.cache_clear()
    monkeypatch.setattr(llm_module, "OpenAIEmbeddings", lambda **kwargs: embedder)
    yield fake
    llm_module.embeddings.cache_clear()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Fresh settings with Qdrant, SQLite and snapshots in a temporary folder."""
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "history.sqlite3"))
    monkeypatch.setenv("SNAPSHOT_PATH", str(tmp_path / "snapshots"))
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()
