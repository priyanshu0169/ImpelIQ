"""
Query planning: turn what the user typed into good search queries.

One structured LLM call does three advanced-RAG jobs at once (one call, not three,
because each call adds ~0.5-1s of latency):

1. Query rewriting - "and do you do that in Europe?" means nothing to a search
   index. Using the conversation history, rewrite it into a standalone question.
2. Multi-query - search with a few different phrasings, and split multi-part
   questions ("compare X and Y") into one query per part. Different wordings
   surface different chunks; this is the cheap form of multi-hop retrieval.
3. Metadata filtering - say which kinds of content probably hold the answer
   ("show me a case study" -> guides). The retriever uses this as a *soft* filter:
   it searches the suggested types in addition to everything, never instead of it,
   so a wrong guess can only add candidates, never hide the right one.

If the planner fails for any reason, retrieval still runs with the original
question - planning improves retrieval, it must never break it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from shopsage.llm import structured, utility_llm
from shopsage.logging_setup import get_logger
from shopsage.rag.trace import RetrievalTrace
from shopsage.site_profile import ContentType, Retrieval, SiteProfile

logger = get_logger(__name__)

# What each content type means, so the planner can choose sensibly.
CONTENT_TYPE_GUIDE = """
- page: general website pages (about us, services, industries, leadership, contact)
- guide: case studies, white papers, webinars, events
- blog: blog posts and news / press releases (time-sensitive)
- policy: privacy, terms, cookie and other policies
- faq: question-and-answer content
- navigation: the site's menus - complete lists of services, industries, products, resources
- other: job listings and anything unclassified
"""


class QueryPlan(BaseModel):
    standalone_question: str = Field(
        description="The user's latest question rewritten to be fully understandable without the conversation history"
    )
    search_queries: list[str] = Field(
        description="1 to N short, specific knowledge-base search queries: alternative phrasings of the question, and one query per part of a multi-part question"
    )
    content_types: list[ContentType] = Field(
        default_factory=list,
        description="Content types most likely to contain the answer. Empty list if unsure or if any type could.",
    )


def format_history(history: list[dict], limit: int = 6) -> str:
    lines = [f"{turn['role']}: {turn['content'][:500]}" for turn in history[-limit:]]
    return "\n".join(lines) if lines else "(no earlier messages)"


async def plan_queries(
    question: str,
    history: list[dict],
    profile: SiteProfile,
    settings: Retrieval,
    trace: RetrievalTrace | None = None,
) -> QueryPlan:
    """Plan the searches for one question, honouring the on/off switches in `settings`."""
    fallback = QueryPlan(standalone_question=question, search_queries=[question])
    if not (settings.query_rewriting or settings.multi_query or settings.metadata_filtering):
        if trace is not None:
            trace.planning["status"] = "skipped (rewriting, multi-query and type hints are off)"
        return fallback

    how_many = settings.max_queries if settings.multi_query else 1
    prompt = f"""
You are planning knowledge-base searches for {profile.identity.assistant_name}, the assistant on
the website of {profile.identity.company_name}.

Conversation so far:
{format_history(history)}

The user's latest message:
{question}

1. Rewrite the latest message as a standalone question, resolving words like "it", "they", "that"
   from the conversation. If it is already standalone, repeat it unchanged.
2. Write up to {how_many} search queries. Each must be SHORT and specific, focused on the key terms
   most likely to appear in the relevant web page. Use different phrasings or synonyms, and if the
   question has several parts or compares several things, give each part its own query.
   Do not mention the company name unless the question is about the company in general.
3. Optionally pick the content types most likely to contain the answer:
{CONTENT_TYPE_GUIDE}
   Choose "navigation" when the user asks for a complete list (all services, which industries...).
   Leave the list empty when unsure.
"""
    try:
        plan: QueryPlan = await structured(utility_llm(), QueryPlan).ainvoke(prompt)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "query planning failed; using the original question",
            extra={"fields": {"error": str(error)[:200]}},
        )
        if trace is not None:
            trace.planning["status"] = (
                f"failed ({type(error).__name__}); searched with the original question"
            )
        return fallback

    if trace is not None:
        trace.planning["status"] = "planned"
        trace.planning["planner_queries"] = list(plan.search_queries)
        trace.planning["planner_content_types"] = list(plan.content_types)

    standalone = plan.standalone_question.strip() if settings.query_rewriting else question
    queries = (
        [query.strip() for query in plan.search_queries if query.strip()]
        if settings.multi_query
        else []
    )
    # Always search the standalone question itself too; de-duplicate, keep order.
    unique: list[str] = []
    for query in [standalone or question, *queries]:
        if query.lower() not in {existing.lower() for existing in unique}:
            unique.append(query)

    return QueryPlan(
        standalone_question=standalone or question,
        search_queries=unique[: settings.max_queries + 1],
        content_types=plan.content_types if settings.metadata_filtering else [],
    )
