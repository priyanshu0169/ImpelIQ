"""
Conversation history: what the assistant remembers between questions.

Three interchangeable stores, chosen by CONVERSATION_STORE:

  memory - a dict in this process. Lost on restart; wrong with more than one replica
           (each replica would remember a different half of the conversation).
  sqlite - a file on disk. Survives restarts. Needs no server. Right for one host.
  redis  - shared by every replica. Right for a scaled-out deployment.

All three keep the same contract: history is per (site_id, conversation_id), only
the newest `max_stored` messages are kept, and an idle conversation expires.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path
from typing import Protocol

from shopsage.logging_setup import get_logger
from shopsage.settings import Settings

logger = get_logger(__name__)

Turn = dict  # {"role": "user" | "assistant", "content": str}


class ConversationStore(Protocol):
    async def history(self, site_id: str, conversation_id: str, limit: int) -> list[Turn]: ...
    async def append(self, site_id: str, conversation_id: str, turns: list[Turn]) -> None: ...
    async def ping(self) -> None: ...
    async def close(self) -> None: ...


class MemoryConversationStore:
    MAX_CONVERSATIONS = 1000  # oldest conversations are evicted beyond this

    def __init__(self, idle_timeout_seconds: float, max_stored: int) -> None:
        self.idle_timeout = idle_timeout_seconds
        self.max_stored = max_stored
        self._data: OrderedDict[str, tuple[float, list[Turn]]] = OrderedDict()

    def _live(self, key: str) -> list[Turn]:
        entry = self._data.get(key)
        if entry is None:
            return []
        touched, turns = entry
        if time.time() - touched > self.idle_timeout:
            del self._data[key]
            return []
        return turns

    async def history(self, site_id: str, conversation_id: str, limit: int) -> list[Turn]:
        return list(self._live(f"{site_id}:{conversation_id}")[-limit:])

    async def append(self, site_id: str, conversation_id: str, turns: list[Turn]) -> None:
        key = f"{site_id}:{conversation_id}"
        combined = (self._live(key) + turns)[-self.max_stored :]
        self._data[key] = (time.time(), combined)
        self._data.move_to_end(key)
        while len(self._data) > self.MAX_CONVERSATIONS:
            self._data.popitem(last=False)

    async def ping(self) -> None:
        return None

    async def close(self) -> None:
        return None


class SqliteConversationStore:
    """
    SQLite is synchronous, so each call runs in a worker thread (asyncio.to_thread)
    to keep the web server's event loop free while the disk is busy.
    """

    def __init__(self, path: Path, idle_timeout_seconds: float, max_stored: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.idle_timeout = idle_timeout_seconds
        self.max_stored = max_stored
        self._connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._connection.execute("PRAGMA journal_mode=WAL")  # readers don't block writers
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
                   site_id TEXT NOT NULL,
                   conversation_id TEXT NOT NULL,
                   turns TEXT NOT NULL,
                   touched_at REAL NOT NULL,
                   PRIMARY KEY (site_id, conversation_id))"""
        )
        self._lock = asyncio.Lock()

    def _read(self, site_id: str, conversation_id: str) -> list[Turn]:
        row = self._connection.execute(
            "SELECT turns, touched_at FROM conversations WHERE site_id=? AND conversation_id=?",
            (site_id, conversation_id),
        ).fetchone()
        if row is None or time.time() - row[1] > self.idle_timeout:
            return []
        return json.loads(row[0])

    def _write(self, site_id: str, conversation_id: str, turns: list[Turn]) -> None:
        combined = (self._read(site_id, conversation_id) + turns)[-self.max_stored :]
        self._connection.execute(
            "INSERT OR REPLACE INTO conversations VALUES (?, ?, ?, ?)",
            (site_id, conversation_id, json.dumps(combined, ensure_ascii=False), time.time()),
        )
        # Housekeeping: forget conversations idle for longer than the timeout.
        self._connection.execute(
            "DELETE FROM conversations WHERE touched_at < ?", (time.time() - self.idle_timeout,)
        )

    async def history(self, site_id: str, conversation_id: str, limit: int) -> list[Turn]:
        turns = await asyncio.to_thread(self._read, site_id, conversation_id)
        return turns[-limit:]

    async def append(self, site_id: str, conversation_id: str, turns: list[Turn]) -> None:
        async with self._lock:  # read-modify-write must not interleave
            await asyncio.to_thread(self._write, site_id, conversation_id, turns)

    async def ping(self) -> None:
        await asyncio.to_thread(self._connection.execute, "SELECT 1")

    async def close(self) -> None:
        self._connection.close()


class RedisConversationStore:
    """A Redis list per conversation; Redis expires idle conversations by itself."""

    def __init__(self, url: str, prefix: str, idle_timeout_seconds: float, max_stored: int) -> None:
        try:
            from redis.asyncio import Redis
        except ImportError as error:  # pragma: no cover - depends on installed extras
            raise RuntimeError(
                "CONVERSATION_STORE=redis needs: pip install 'shopsage[redis]'"
            ) from error
        self.redis = Redis.from_url(url, decode_responses=True)
        self.prefix = prefix
        self.ttl = int(idle_timeout_seconds)
        self.max_stored = max_stored

    def _key(self, site_id: str, conversation_id: str) -> str:
        return f"{self.prefix}:{site_id}:{conversation_id}"

    async def history(self, site_id: str, conversation_id: str, limit: int) -> list[Turn]:
        raw = await self.redis.lrange(self._key(site_id, conversation_id), -limit, -1)
        return [json.loads(item) for item in raw]

    async def append(self, site_id: str, conversation_id: str, turns: list[Turn]) -> None:
        key = self._key(site_id, conversation_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *[json.dumps(turn, ensure_ascii=False) for turn in turns])
            pipe.ltrim(key, -self.max_stored, -1)
            pipe.expire(key, self.ttl)
            await pipe.execute()

    async def ping(self) -> None:
        await self.redis.ping()

    async def close(self) -> None:
        await self.redis.aclose()


def create_conversation_store(
    settings: Settings, idle_timeout_minutes: int, max_stored: int
) -> ConversationStore:
    idle = idle_timeout_minutes * 60
    if settings.conversation_store == "redis":
        return RedisConversationStore(
            settings.redis_url, settings.redis_key_prefix, idle, max_stored
        )
    if settings.conversation_store == "sqlite":
        return SqliteConversationStore(settings.sqlite_path, idle, max_stored)
    if settings.is_production:
        logger.warning("conversation history is in process memory; it is lost on restart")
    return MemoryConversationStore(idle, max_stored)
