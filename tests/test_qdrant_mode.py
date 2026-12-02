"""
Regression: which Qdrant client gets built.

No QDRANT_URL must mean embedded (local, in-process) Qdrant with no network at all;
an explicit QDRANT_URL must still mean a standalone server. The embedded tests never
touch the network; constructing the server client makes qdrant-client try a version
check against localhost, which fails harmlessly (a UserWarning) when no server runs.
"""

from __future__ import annotations

from qdrant_client.async_qdrant_remote import AsyncQdrantRemote
from qdrant_client.local.async_qdrant_local import AsyncQdrantLocal

from shopsage.settings import Settings
from shopsage.vector_store import KnowledgeStore


def _env_file(tmp_path, body: str):
    path = tmp_path / ".env"
    path.write_text(body, encoding="utf-8")
    return path


async def test_no_qdrant_url_means_embedded_local_qdrant(tmp_path, monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    settings = Settings(_env_file=None, QDRANT_PATH=str(tmp_path / "qdrant"))

    store = KnowledgeStore(settings)
    try:
        assert settings.qdrant_url == ""
        assert store.embedded is True
        assert isinstance(store.client._client, AsyncQdrantLocal)
        # Proves it works with no server: a real round trip against the local folder.
        await store.ensure_collection()
        assert await store.exists()
        assert (tmp_path / "qdrant").is_dir()
    finally:
        await store.close()


async def test_commented_out_qdrant_url_in_env_file_means_embedded(tmp_path, monkeypatch):
    # The exact shape of a migrated .env: the Docker URL kept, but commented out.
    monkeypatch.delenv("QDRANT_URL", raising=False)
    env_file = _env_file(tmp_path, "LLM_API_KEY=x\n# QDRANT_URL=http://localhost:6433\n")
    settings = Settings(_env_file=env_file, QDRANT_PATH=str(tmp_path / "qdrant"))

    store = KnowledgeStore(settings)
    try:
        assert settings.qdrant_url == ""
        assert isinstance(store.client._client, AsyncQdrantLocal)
    finally:
        await store.close()


async def test_explicit_qdrant_url_still_means_standalone_server(tmp_path, monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    env_file = _env_file(tmp_path, "QDRANT_URL=http://localhost:6433\n")
    settings = Settings(_env_file=env_file, QDRANT_PATH=str(tmp_path / "qdrant"))

    store = KnowledgeStore(settings)
    try:
        assert settings.qdrant_url == "http://localhost:6433"
        assert store.embedded is False
        assert isinstance(store.client._client, AsyncQdrantRemote)
    finally:
        await store.close()


async def test_recreate_really_empties_embedded_qdrant(tmp_path, monkeypatch):
    # Regression: on Windows, embedded Qdrant could not delete the open storage file,
    # so `--recreate` silently reloaded every old point into the "new" collection.
    from qdrant_client import models

    monkeypatch.delenv("QDRANT_URL", raising=False)
    path = str(tmp_path / "qdrant")
    store = KnowledgeStore(Settings(_env_file=None, QDRANT_PATH=path, EMBEDDING_DIMENSIONS=4))
    try:
        await store.ensure_collection()
        await store.upsert(
            [models.PointStruct(id=1, vector={"dense": [1.0, 0, 0, 0]}, payload={"site_id": "s"})]
        )
        await store.recreate()
        assert (await store.client.count(store.collection, exact=True)).count == 0
    finally:
        await store.close()

    # The usual reason to recreate: a new embedding model with another dimension.
    store = KnowledgeStore(Settings(_env_file=None, QDRANT_PATH=path, EMBEDDING_DIMENSIONS=3))
    try:
        await store.recreate()
        await store.upsert([models.PointStruct(id=2, vector={"dense": [0, 1.0, 0]}, payload={})])
        assert (await store.client.count(store.collection, exact=True)).count == 1
    finally:
        await store.close()
