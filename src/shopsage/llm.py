"""
LangChain model factories: the only place that knows which LLM gateway is used.

Everything else asks for "the answering model", "the utility model" or "the
embeddings" and never learns the provider, URL or key. Swapping gateways is an
environment change, never a code change.

Three chat models, because different jobs deserve different trade-offs:

* answer_llm()  - writes the customer-facing answer (streams).
* utility_llm() - the pipeline's helper calls: query planning, reranking,
                  chunk enrichment, compression. Deterministic (temperature 0).
* judge_llm()   - grades answers during evaluation (LLM-as-a-judge).
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from shopsage.settings import get_settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


@lru_cache(maxsize=8)
def chat_model(model: str, temperature: float, max_tokens: int | None = None) -> ChatOpenAI:
    """Build (and cache) a ChatOpenAI client for any OpenAI-compatible gateway."""
    settings = get_settings()
    return ChatOpenAI(
        model=model,
        api_key=settings.llm_api_key.get_secret_value() or "not-set",
        base_url=settings.llm_base_url or None,  # None = api.openai.com
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=settings.llm_timeout_ms / 1000,
        max_retries=settings.llm_max_attempts,
        # Ask for token counts on streams too, so cost stays visible in metrics.
        stream_usage=True,
    )


def answer_llm() -> ChatOpenAI:
    settings = get_settings()
    return chat_model(settings.llm_model, settings.llm_temperature, settings.llm_max_tokens)


def utility_llm() -> ChatOpenAI:
    # Temperature 0: planning and ranking should be as repeatable as possible.
    # Larger token budget: enrichment and LLM chunking return long structured lists.
    return chat_model(get_settings().utility_model, 0.0, 8192)


def judge_llm() -> ChatOpenAI:
    return chat_model(get_settings().judge_model, 0.0, 2048)


def structured(llm: BaseChatModel, schema: type[SchemaT]) -> Runnable:
    """
    Wrap a chat model so it returns a validated Pydantic object instead of text.

    This is LangChain's `with_structured_output`: the schema (field names, types and
    `Field(description=...)` texts) is sent to the model, and the reply is parsed and
    validated into `schema`. The method (json_schema / function_calling / json_mode)
    is configurable because gateways differ in what they support.
    """
    return llm.with_structured_output(schema, method=get_settings().structured_output_method)


@lru_cache(maxsize=1)
def embeddings() -> OpenAIEmbeddings:
    """The embedding model that turns text into dense vectors."""
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.effective_embedding_api_key or "not-set",
        base_url=settings.effective_embedding_base_url or None,
        chunk_size=settings.embedding_batch_size,  # texts per HTTP request
        timeout=settings.embedding_timeout_ms / 1000,
        max_retries=settings.llm_max_attempts,
        # LangChain normally pre-tokenises text with tiktoken and sends token ids.
        # Many OpenAI-compatible gateways only accept plain strings, so send strings.
        check_embedding_ctx_length=False,
    )
