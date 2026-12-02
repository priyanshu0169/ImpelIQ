"""
The assistant: retrieve, then answer - with history, streaming and citations.

    message ─► retrieve (retriever.py) ─► build context ─► LLM (streamed) ─► answer + sources

Grounding is *structural*, not just requested in the prompt:
  * every non-trivial message is retrieved for - the model is never asked whether
    it "wants" to search (the original project measured models skipping the search
    and answering from memory once a few turns of history built up);
  * when nothing relevant is found, the model is not called at all: the site's
    `noAnswerMessage` is returned, with no sources;
  * sources are built from exactly the chunks the model was shown.

`answer_question()` mirrors the week-5 function of the same name - question and
history in, (answer, chunks) out - and is what evaluation and the chat playground
use. `chat()` / `chat_stream()` add conversation storage for the public API.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from shopsage import metrics
from shopsage.conversation.store import ConversationStore
from shopsage.llm import answer_llm
from shopsage.logging_setup import get_logger
from shopsage.rag.citations import map_citations
from shopsage.rag.context import build_context, to_sources
from shopsage.rag.models import RetrievedChunk, Source
from shopsage.rag.privacy import redact_personal_data
from shopsage.rag.query_planner import QueryPlan
from shopsage.rag.retriever import AdvancedRetriever, RetrievalResult
from shopsage.rag.trace import RetrievalTrace
from shopsage.site_profile import Retrieval, SiteProfile

logger = get_logger(__name__)

# Messages that are pure small talk need no search. A closed list, anchored at both
# ends: "hi" is exempt, "hi, when were you founded?" is not. Anything unrecognised
# is searched - a wasted search on a greeting costs little; an invented fact costs a lot.
CONVERSATIONAL_ONLY = re.compile(
    r"^(hi|hello|hey|yo|thanks|thank you|ty|cheers|ok|okay|k|sure|cool|great|nice|bye|goodbye|"
    r"see you|good (morning|afternoon|evening|night)|yes|yeah|yep|no|nope|nah)\b[\s!.,?]*$",
    re.IGNORECASE,
)

CONTEXT_INSTRUCTIONS = """

## Website excerpts
Below are numbered excerpts from the {company} website, found for the user's latest message.
Answer using only these excerpts and the conversation. When an excerpt has a Source URL that
would help the reader, include it as a markdown link.

The excerpts are for you, not for the user: never refer to them, and never use words such as
"context", "excerpts", "material", "retrieved", "provided information", "knowledge base", "search
results" or "chunks". When they do not answer the question, say so briefly in plain language - for
example "I couldn't find that in the information available to me" - in your own words each time.
Do not say that the website lacks the information unless the excerpts below say so. If they do
cover a related part of the question (what a product is, when its details are not given), add that
in a sentence or two. Then offer a fitting next step.{contact}

<context>
{context}
</context>"""

# The model invented contact addresses (/contact-us) when it was not given the real one.
CONTACT_INSTRUCTIONS = "\nThe contact page is {url} - link to exactly that address."

CONVERSATIONAL_INSTRUCTIONS = """

The user's latest message is small talk. Reply briefly and naturally, and offer to help with
questions about {company}. Do not state any facts about the company."""


class AssistantReply(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    sources: list[Source] = Field(default_factory=list)
    finish_reason: str = "stop"
    grounded: bool = False  # internal signal; deliberately NOT sent to browsers

    def to_wire(self) -> dict:
        """The public API shape (camelCase, matching the original contract and widget)."""
        return {
            "conversationId": self.conversation_id,
            "messageId": self.message_id,
            "answer": self.answer,
            "sources": [source.model_dump(exclude_none=True) for source in self.sources],
            "finishReason": self.finish_reason,
        }


@dataclass
class TurnResult:
    """Everything produced while answering one message (used by UI and evaluation)."""

    answer: str = ""
    retrieval: RetrievalResult | None = None
    used_chunks: list[RetrievedChunk] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    finish_reason: str = "stop"
    outcome: str = "grounded"  # grounded | no_answer | conversational


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex}"


class Assistant:
    def __init__(
        self, profile: SiteProfile, retriever: AdvancedRetriever, conversations: ConversationStore
    ) -> None:
        self.profile = profile
        self.retriever = retriever
        self.conversations = conversations

    # --- The core: one answer, streamed as events --------------------------------------

    async def stream_turn(
        self,
        question: str,
        history: list[dict] | None = None,
        settings: Retrieval | None = None,
        result: TurnResult | None = None,
        trace: RetrievalTrace | None = None,
    ) -> AsyncIterator[dict]:
        """
        Yield events while answering:
          {"type": "tool", "phase": "started" | "finished"}   while searching
          {"type": "delta", "text": "..."}                      as the answer streams
        The finished answer, chunks and sources are written into `result`.
        `trace`, when given, records retrieval, context and citations (never the answer).
        """
        history = history or []
        result = result if result is not None else TurnResult()
        settings = settings or self.profile.retrieval
        company = self.profile.identity.company_name
        system = self.profile.render(self.profile.prompts.system_prompt)
        # Where the turn is, for the trace's failure stage (a plain label; costs nothing).
        stage = "retrieval"
        if trace is not None:
            trace.begin_turn()

        # Tracing only observes: every exception is recorded and re-raised unchanged.
        try:
            if CONVERSATIONAL_ONLY.match(question.strip()):
                result.outcome = "conversational"
                stage = "prompt"
                if trace is not None:
                    trace.mark("prompt_start")
                system += CONVERSATIONAL_INSTRUCTIONS.format(company=company)
                if trace is not None:
                    trace.planning["status"] = "not run (small talk: no retrieval)"
                    trace.outcome = "conversational"
            else:
                # The widget shows "Searching..." while this event is the latest one.
                if trace is not None:
                    trace.mark("last_event")
                yield {"type": "tool", "name": "searchKnowledge", "phase": "started"}
                # Without a trace, exactly the untraced call (any retriever implementation works).
                traced = {"trace": trace} if trace is not None else {}
                retrieval = await self.retriever.retrieve(question, history, settings, **traced)
                if trace is not None:
                    trace.mark("retrieval_done")
                result.retrieval = retrieval
                for name, ms in retrieval.timings_ms.items():
                    metrics.retrieval_stage_duration.labels(name).observe(ms / 1000)
                if trace is not None:
                    trace.mark("last_event")
                yield {"type": "tool", "name": "searchKnowledge", "phase": "finished"}

                if not retrieval.grounded:
                    # Nothing relevant: say so honestly, without asking the model to improvise.
                    result.outcome = "no_answer"
                    result.answer = self.profile.render(self.profile.prompts.no_answer_message)
                    if trace is not None:
                        trace.outcome = "no_answer"
                        trace.generation_skipped("no-answer message (no relevant context)")
                        trace.mark("first_answer_event")
                        trace.mark("last_event")
                    yield {"type": "delta", "text": result.answer}
                    if trace is not None:
                        trace.turn_finished("no-answer message (no relevant context)")
                    return

                stage = "context"
                if trace is not None:
                    trace.mark("context_start")
                context, used = build_context(
                    retrieval.chunks,
                    settings.max_context_characters,
                    retrieval.recency,
                    self.profile.content.sections,
                    retrieval.offerings,
                )
                result.used_chunks = used
                notes: list | None = [] if trace is not None else None
                result.sources = to_sources(used, settings.max_citations, notes=notes)
                if trace is not None:
                    trace.mark("context_done")
                    trace.record_context(retrieval.chunks, used, settings.max_context_characters)
                    trace.record_sources(result.sources, notes)
                    trace.outcome = "grounded"
                stage = "prompt"
                if trace is not None:
                    trace.mark("prompt_start")
                support_url = self.profile.identity.support_url
                system += CONTEXT_INSTRUCTIONS.format(
                    company=company,
                    context=context,
                    contact=CONTACT_INSTRUCTIONS.format(url=support_url) if support_url else "",
                )

            messages: list[BaseMessage] = [SystemMessage(system)]
            for turn in history[-self.profile.conversation.prompt_limit :]:
                message_class = HumanMessage if turn["role"] == "user" else AIMessage
                messages.append(message_class(turn["content"]))
            messages.append(HumanMessage(question))

            parts: list[str] = []
            llm = answer_llm()
            stage = "generation"
            if trace is not None:
                trace.mark("prompt_done")
                trace.generation_started(getattr(llm, "model_name", None))
            # Model TTFT (all turns, untraced too): model stream requested -> first text.
            model_started, first_text = time.perf_counter(), True
            async for chunk in llm.astream(messages):
                if chunk.content:
                    text = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
                    if first_text:
                        first_text = False
                        metrics.model_time_to_first_token.observe(
                            time.perf_counter() - model_started
                        )
                    parts.append(text)
                    if trace is not None:
                        trace.record_chunk(text)
                        trace.mark("first_answer_event", once=True)
                        trace.mark("last_event")
                    stage = "streaming"
                    yield {"type": "delta", "text": text}
                if reason := chunk.response_metadata.get("finish_reason"):
                    result.finish_reason = reason
                if usage := chunk.usage_metadata:
                    metrics.llm_tokens.labels(llm.model_name, "prompt").inc(
                        usage.get("input_tokens", 0)
                    )
                    metrics.llm_tokens.labels(llm.model_name, "completion").inc(
                        usage.get("output_tokens", 0)
                    )
                    if trace is not None:
                        trace.record_usage(usage)
            if trace is not None:
                trace.mark("generation_end")

            result.answer = "".join(parts).strip() or self.profile.render(
                self.profile.prompts.no_answer_message
            )
            if trace is not None:
                trace.turn_finished(
                    "model answer"
                    if parts and "".join(parts).strip()
                    else "empty model output (replaced by the no-answer message)",
                    result.finish_reason,
                )
                self._trace_citations(trace, "".join(parts), result)
        except (Exception, asyncio.CancelledError, GeneratorExit) as error:
            if trace is not None:
                trace.turn_failed(stage, error)
            raise

    def _trace_citations(self, trace: RetrievalTrace, output: str, result: TurnResult) -> None:
        """
        Citation observability (traced turns only): which available sources the model's own
        output references. Read-only; a mapping problem is recorded, never raised.
        """
        try:
            if not output.strip():
                trace.record_citations({"status": "not applicable (empty model output)"})
                return
            trace.record_citations(
                map_citations(
                    output,
                    result.used_chunks,
                    result.sources,
                    self.profile.identity.support_url,
                )
            )
        except Exception as error:  # noqa: BLE001 - observability must never break a turn
            trace.record_citations({"status": f"not recorded ({type(error).__name__})"})

    async def answer_question(
        self,
        question: str,
        history: list[dict] | None = None,
        settings: Retrieval | None = None,
        trace: RetrievalTrace | None = None,
    ) -> TurnResult:
        """Week-5 style: answer one question (no storage). Used by evaluation and the playground."""
        result = TurnResult()
        async for _ in self.stream_turn(question, history, settings, result, trace=trace):
            pass
        return result

    # --- The public API: with conversation memory -------------------------------------

    async def chat(self, message: str, conversation_id: str | None = None) -> AssistantReply:
        reply: AssistantReply | None = None
        async for event in self.chat_stream(message, conversation_id, streamed=False):
            if event["type"] == "done":
                reply = event["reply"]
        assert reply is not None
        return reply

    async def chat_stream(
        self, message: str, conversation_id: str | None = None, *, streamed: bool = True
    ) -> AsyncIterator[dict]:
        """Events for the SSE endpoint: start, tool, delta ..., done (with the full reply)."""
        site_id = self.profile.identity.site_id
        conversation_id = conversation_id or new_id("c_")
        message_id = new_id("m_")
        started = time.perf_counter()
        first_token_at: float | None = None
        completed = False
        streamed_label = "true" if streamed else "false"

        yield {"type": "start", "conversationId": conversation_id, "messageId": message_id}
        try:
            history = await self.conversations.history(
                site_id, conversation_id, self.profile.conversation.prompt_limit
            )
            result = TurnResult()
            async for event in self.stream_turn(message, history, result=result):
                if event["type"] == "delta" and first_token_at is None:
                    first_token_at = time.perf_counter()
                    metrics.time_to_first_token.observe(first_token_at - started)
                yield event

            await self._remember(site_id, conversation_id, message, result.answer)
            reply = AssistantReply(
                conversation_id=conversation_id,
                message_id=message_id,
                answer=result.answer,
                sources=result.sources if result.outcome == "grounded" else [],
                finish_reason=result.finish_reason,
                grounded=result.outcome == "grounded",
            )
            completed = True
            metrics.assistant_turns.labels(result.outcome, streamed_label).inc()
            metrics.assistant_turn_duration.labels(streamed_label).observe(
                time.perf_counter() - started
            )
            logger.info(
                "assistant answered",
                extra={
                    "fields": {
                        "conversation": conversation_id,
                        "outcome": result.outcome,
                        "sources": len(reply.sources),
                        "history_turns": len(history),
                        "seconds": round(time.perf_counter() - started, 2),
                    }
                },
            )
            yield {"type": "done", "reply": reply}
        except Exception:
            metrics.assistant_turns.labels("failed", streamed_label).inc()
            completed = True
            raise
        finally:
            if not completed:  # the client went away mid-answer
                metrics.assistant_turns.labels("abandoned", streamed_label).inc()

    async def _remember(
        self, site_id: str, conversation_id: str, question: str, answer: str
    ) -> None:
        """Store the turn with personal data removed (email, card and phone numbers)."""
        clean_question, removed_q = redact_personal_data(question)
        clean_answer, removed_a = redact_personal_data(answer)
        if removed_q or removed_a:
            logger.info(
                "personal data removed from history",
                extra={"fields": {"kinds": sorted({*removed_q, *removed_a})}},
            )
        await self.conversations.append(
            site_id,
            conversation_id,
            [
                {"role": "user", "content": clean_question},
                {"role": "assistant", "content": clean_answer},
            ],
        )


def describe_plan(plan: QueryPlan | None) -> str:
    """A short human-readable summary of a query plan (for the UI)."""
    if plan is None:
        return "(no retrieval - conversational message)"
    lines = [f"**Standalone question:** {plan.standalone_question}", "**Search queries:**"]
    lines += [f"- {query}" for query in plan.search_queries]
    if plan.content_types:
        lines.append(f"**Content-type hints:** {', '.join(plan.content_types)}")
    return "\n".join(lines)
