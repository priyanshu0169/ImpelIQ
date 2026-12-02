"""
The composition root: build every long-lived object exactly once per process.

Why a single shared instance matters here: embedded Qdrant locks its data folder,
so a second client in the same process would fail. The API, the admin UI and the
evaluation code therefore all share the objects created below.
"""

from __future__ import annotations

from dataclasses import dataclass

from shopsage.conversation.store import ConversationStore, create_conversation_store
from shopsage.rag.assistant import Assistant
from shopsage.rag.retriever import AdvancedRetriever
from shopsage.settings import Settings, get_settings
from shopsage.site_profile import SiteProfile, get_site_profile
from shopsage.vector_store import KnowledgeStore


@dataclass
class Services:
    settings: Settings
    profile: SiteProfile
    store: KnowledgeStore
    retriever: AdvancedRetriever
    conversations: ConversationStore
    assistant: Assistant

    async def close(self) -> None:
        await self.conversations.close()
        await self.store.close()


_services: Services | None = None


def get_services() -> Services:
    """Create the shared services on first use, then return the same ones every time."""
    global _services
    if _services is None:
        settings = get_settings()
        profile = get_site_profile()
        store = KnowledgeStore(settings)
        retriever = AdvancedRetriever(store, profile)
        conversations = create_conversation_store(
            settings,
            profile.conversation.session_idle_timeout_minutes,
            profile.conversation.stored_limit,
        )
        _services = Services(
            settings=settings,
            profile=profile,
            store=store,
            retriever=retriever,
            conversations=conversations,
            assistant=Assistant(profile, retriever, conversations),
        )
    return _services


async def close_services() -> None:
    global _services
    if _services is not None:
        await _services.close()
        _services = None
