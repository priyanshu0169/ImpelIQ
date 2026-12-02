"""
The admin dashboard (Gradio), served at /admin by the API server or on its own
with `shopsage ui`.

Navigation (five areas; every original tab kept)
------------------------------------------------
Overview · Chat playground · Quality (Scorecard, Runs & comparison, Advanced metrics,
Retrieval evaluation, Answer evaluation) · Observability (Retrieval trace, Answer
observability) · Knowledge. The app bar holds the brand, the Pipeline settings button
(a drawer on the right, grouped and explained) and the light/dark toggle. The console is
dark by default (components.build_theme, THEME_BOOT_JS).

Tabs
----
* Overview          - is the assistant working (local checks only), what it knows, how well
                      it performs (saved runs, sourced), what needs attention, recent activity.
                      Saved runs and the store only: no AI gateway calls.
* Chat playground   - talk to the assistant and see *why* it answered: the sources shown,
                      the query plan and retrieval funnel, the evidence given to the model,
                      and a link to the full trace. Stop, retry and new conversation.
* Quality           - a plain-language scorecard with every metric explained; every saved run
                      with comparisons; the methodology and baseline comparison; and the two
                      evaluation runs (which call the gateway, behind an explicit confirmation).
* Observability     - saved traces as a visual journey (retrieval, then answer), with every
                      technical section kept underneath. Never re-runs a query.
* Knowledge         - documents, passages, coverage and data-quality checks, plus the vector map.

The Pipeline settings switch each advanced RAG technique on or off for the playground and
for new evaluation runs, without editing the site profile - and never change saved runs.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from html import escape
from pathlib import Path

import gradio as gr
import pandas as pd

from shopsage.evaluation.evaluator import (
    evaluate_answer,
    evaluate_retrieval,
    run_concurrently,
    save_run,
    summarize_answers,
    summarize_retrieval,
)
from shopsage.evaluation.test_data import TEST_FILE, load_tests, tests_from_golden_questions
from shopsage.evaluation.trace_store import save_traces
from shopsage.rag.assistant import TurnResult, describe_plan
from shopsage.rag.trace import RetrievalTrace, error_category
from shopsage.services import Services
from shopsage.settings import PROJECT_ROOT
from shopsage.site_profile import Retrieval
from shopsage.ui import components as ui_parts
from shopsage.ui.answer_tab import build_answer_tab
from shopsage.ui.components import DASHBOARD_CSS  # noqa: F401 - mounted by app.py / cli.py
from shopsage.ui.components import cards as _cards
from shopsage.ui.components import round_value as _round
from shopsage.ui.knowledge import CorpusCache, build_knowledge_tab
from shopsage.ui.overview import build_overview_tab, build_reference_runs
from shopsage.ui.quality import build_scorecard_tab, methodology_html
from shopsage.ui.runs_tab import build_runs_tab
from shopsage.ui.trace_tab import (
    PLAYGROUND_SOURCE,
    TRACE_TAB_ID,
    SessionTraces,
    build_trace_tab,
    open_trace,
    safe_link,
)
from shopsage.visualize import ProjectionCache

THEME = ui_parts.build_theme()

# The techniques the pipeline panel switches, in display order: (label, Retrieval field).
PIPELINE_FLAGS = (
    ("Query rewriting", "query_rewriting"),
    ("Multi-query", "multi_query"),
    ("Hybrid search", "hybrid_search"),
    ("Metadata filtering", "metadata_filtering"),
    ("LLM reranking", "reranking"),
    ("Context compression", "context_compression"),
)

# What each setting does, in plain words (shown under the control in the settings drawer).
SETTINGS_HELP = {
    "query_rewriting": "Rewrites a follow-up such as “and in Europe?” into a question that "
    "stands on its own before searching.",
    "multi_query": "Searches several phrasings of the question, so one unlucky wording does "
    "not miss the answer.",
    "hybrid_search": "Adds exact keyword search (BM25) to meaning-based search. Helps with "
    "names, products and acronyms.",
    "metadata_filtering": "Lets the planner limit searches to the content types a question is "
    "about, such as case studies or events.",
    "reranking": "An AI model scores every candidate 0-10 for how well it answers the question "
    "and drops weak ones. More accurate, a little slower.",
    "context_compression": "Shortens each passage to its relevant sentences before answering. "
    "One extra AI call per question.",
    "top_k": "How many relevant passages are passed to the AI model when generating an answer. "
    "More gives more context, but also more noise and cost.",
    "min_score": "Meaning-based matches below this similarity are ignored. Higher is stricter: "
    "fewer, closer matches.",
    "min_rerank": "Passages the reranker scores below this (0-10) are dropped. If nothing "
    "passes, the assistant says it does not know.",
}

PLAN_EMPTY = ui_parts.empty_state(
    "Retrieval details appear here",
    "Ask a question to see how it was handled: the query plan, how many passages were found "
    "and kept, and how long each retrieval stage took.",
    "search",
)
CONTEXT_EMPTY = ui_parts.empty_state(
    "Evidence appears here",
    "The passages given to the answering model, with their relevance scores and a link to "
    "each source page.",
    "layers",
)
SOURCES_EMPTY = ui_parts.empty_state(
    "Sources appear here",
    "The citation cards shown to the visitor under the answer.",
    "link",
)
CHAT_PLACEHOLDER = (
    "**Ask a question the way a visitor would.**\n\n"
    "The answer streams here as it is written; the *Behind the answer* panel explains how it "
    "was found."
)
WORKING = "*Working…*"
SEARCHING = "*Searching the knowledge base…*"
STOPPED = "*Stopped before an answer was written.*"


def changed_settings(defaults: Retrieval, *values) -> int:
    """How many pipeline settings differ from the site profile."""
    flags = values[: len(PIPELINE_FLAGS)]
    top_k, min_score, min_rerank = values[len(PIPELINE_FLAGS) :]
    changed = sum(
        bool(on) != bool(getattr(defaults, field))
        for (_, field), on in zip(PIPELINE_FLAGS, flags, strict=True)
    )
    changed += int(top_k) != defaults.top_k
    changed += float(min_score) != defaults.min_score
    changed += float(min_rerank) != defaults.min_rerank_score
    return changed


def settings_button_label(changed: int) -> str:
    return f"Pipeline settings · {changed} changed" if changed else "Pipeline settings"


def pipeline_summary_html(defaults: Retrieval, *values) -> str:
    """
    What the pipeline settings are right now, shown where they matter (playground and the
    evaluation tabs), with anything that differs from the site profile marked.
    """
    flags = values[: len(PIPELINE_FLAGS)]
    top_k, min_score, min_rerank = values[len(PIPELINE_FLAGS) :]
    chips, changed = [], 0
    for (label, field), on in zip(PIPELINE_FLAGS, flags, strict=True):
        differs = bool(on) != bool(getattr(defaults, field))
        changed += differs
        text = f"{label}{'' if on else ' off'}{' *' if differs else ''}"
        chips.append(ui_parts.chip(text, "ss-info" if on else "ss-neutral"))
    numbers = (
        ("top k", int(top_k), defaults.top_k),
        ("dense floor", float(min_score), defaults.min_score),
        ("rerank floor", float(min_rerank), defaults.min_rerank_score),
    )
    for label, value, default in numbers:
        differs = value != default
        changed += differs
        chips.append(ui_parts.chip(f"{label} {value:g}{' *' if differs else ''}", "ss-neutral"))
    state = (
        ui_parts.chip(f"{changed} setting(s) differ from the site profile (*)", "ss-warn")
        if changed
        else ui_parts.chip("site profile defaults", "ss-ok")
    )
    on = sum(bool(v) for v in flags)
    return ui_parts.wrap(
        '<details class="ss-settings-line"><summary style="font-size:12.5px;font-weight:500">'
        '<span class="ss-muted" style="display:inline-flex;align-items:center;gap:6px">'
        f"{ui_parts.icon('sliders', 14)}Retrieval settings:</span> {state} "
        f'<span class="ss-muted">{on} of {len(PIPELINE_FLAGS)} techniques on, top k '
        f"{int(top_k)} · show all</span></summary>"
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center">{"".join(chips)}'
        '<span class="ss-muted" style="font-size:12.5px">· change them with <strong>Pipeline '
        "settings</strong> (top right)</span></div></details>"
    )


def _message_text(content) -> str:
    """Gradio message content may be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content or "")


def _load_test_set(path_text: str):
    path = path_text.strip()
    if path == "golden":
        return tests_from_golden_questions()
    if not path:
        return load_tests(TEST_FILE)
    # Relative paths are relative to the project folder, wherever the server was started.
    return load_tests(Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path)


def brand_html(identity) -> str:
    return ui_parts.wrap(
        '<div class="ss-brand">'
        f'<span class="ss-mark" aria-hidden="true">{escape(identity.assistant_name[:1])}</span>'
        f'<div style="min-width:0"><div class="name">{escape(identity.assistant_name)} Admin Console</div>'
        f'<div class="sub"><span>{escape(identity.company_name)}</span>'
        f'<span class="site">· site <code>{escape(identity.site_id)}</code></span>'
        '<span class="env">ShopSage RAG</span></div></div></div>'
    )


def playground_context_html(corpus, collection: str, model: str) -> str:
    """Which knowledge base the playground queries, and how it answers."""
    passages = (
        f"{corpus.chunks:,} passages · {len(corpus.documents):,} documents"
        if corpus
        else "not loaded"
    )
    items = [
        ("book", "Knowledge base", f"{escape(collection)} · {passages}"),
        ("sparkles", "Answer model", escape(model or "not configured")),
        ("zap", "Responses", "streamed as they are written"),
    ]
    body = "".join(
        f'<span class="item">{ui_parts.icon(name, 15)}{label}: <b>{value}</b></span>'
        for name, label, value in items
    )
    return ui_parts.wrap(f'<div class="ss-context-bar">{body}</div>')


def build_dashboard(services: Services) -> gr.Blocks:
    profile = services.profile
    defaults = profile.retrieval

    def settings_from(
        rewrite, multi, hybrid, filtering, rerank, compress, top_k, min_score, min_rerank
    ) -> Retrieval:
        return defaults.model_copy(
            update={
                "query_rewriting": rewrite,
                "multi_query": multi,
                "hybrid_search": hybrid,
                "metadata_filtering": filtering,
                "reranking": rerank,
                "context_compression": compress,
                "top_k": int(top_k),
                "min_score": float(min_score),
                "min_rerank_score": float(min_rerank),
            }
        )

    # Shared, in-memory, per process: the corpus payloads and the vector projection
    # are loaded once and re-used by every browser session.
    corpus_cache = CorpusCache()
    projection_cache = ProjectionCache()
    session_traces = SessionTraces()  # playground traces: memory only, last 20 turns

    with gr.Blocks(
        title=f"{profile.identity.assistant_name} - Admin Console", analytics_enabled=False
    ) as ui:
        identity = profile.identity
        # --- App bar ----------------------------------------------------------------------------
        with gr.Row(equal_height=True, elem_id="ss-appbar"):
            gr.HTML(brand_html(identity), elem_id="ss-topbar", min_width=160)
            settings_button = gr.Button(
                "Pipeline settings",
                size="sm",
                variant="secondary",
                scale=0,
                min_width=60,
                elem_id="ss-settings-btn",
            )
            theme_toggle = gr.Button(
                "Theme",
                size="sm",
                variant="secondary",
                scale=0,
                min_width=38,
                elem_id="ss-theme-toggle",
            )
        theme_toggle.click(None, js=ui_parts.THEME_TOGGLE_JS)

        # --- Pipeline settings: a drawer on the right, grouped and explained ----------------
        with gr.Sidebar(
            label="Pipeline settings",
            open=False,
            position="right",
            width=400,
            elem_id="ss-settings",
        ) as settings_drawer:
            gr.HTML(
                ui_parts.wrap(
                    '<div class="ss-page-head"><h2 style="font-size:18px">Pipeline settings</h2></div>'
                    '<p class="ss-lede" style="font-size:13px">How the assistant finds information '
                    "for the <b>Chat playground</b> and for <b>new evaluation runs</b>. Starts from "
                    "the site profile.</p>"
                    + ui_parts.callout(
                        "Saved results are never changed",
                        "Changing a setting does not alter saved evaluation runs, traces or the "
                        "Overview: each saved run keeps the settings it was made with.",
                        icon_name="shield",
                    )
                )
            )

            def group_label(name: str, text: str) -> None:
                gr.HTML(
                    ui_parts.wrap(
                        f'<div class="ss-group-label">{ui_parts.icon(name, 14)}{escape(text)}</div>'
                    )
                )

            group_label("pencil", "Query processing")
            rewrite = gr.Checkbox(
                defaults.query_rewriting,
                label="Query rewriting",
                info=SETTINGS_HELP["query_rewriting"],
            )
            multi = gr.Checkbox(
                defaults.multi_query, label="Multi-query", info=SETTINGS_HELP["multi_query"]
            )
            group_label("search", "Retrieval")
            hybrid = gr.Checkbox(
                defaults.hybrid_search,
                label="Hybrid search (BM25)",
                info=SETTINGS_HELP["hybrid_search"],
            )
            filtering = gr.Checkbox(
                defaults.metadata_filtering,
                label="Metadata filtering",
                info=SETTINGS_HELP["metadata_filtering"],
            )
            with gr.Accordion("Fine-tune retrieval", open=False):
                min_score = gr.Slider(
                    0,
                    1,
                    value=defaults.min_score,
                    step=0.05,
                    label="Dense similarity floor",
                    info=f"{SETTINGS_HELP['min_score']} Site profile: {defaults.min_score:g}.",
                )
            group_label("sort", "Ranking")
            rerank = gr.Checkbox(
                defaults.reranking, label="LLM reranking", info=SETTINGS_HELP["reranking"]
            )
            with gr.Accordion("Fine-tune ranking", open=False):
                min_rerank = gr.Slider(
                    0,
                    10,
                    value=defaults.min_rerank_score,
                    step=0.5,
                    label="Rerank score floor",
                    info=f"{SETTINGS_HELP['min_rerank']} Site profile: {defaults.min_rerank_score:g}.",
                )
            group_label("package", "Context management")
            top_k = gr.Slider(
                1,
                20,
                value=defaults.top_k,
                step=1,
                label="Final chunks (top K)",
                info=f"{SETTINGS_HELP['top_k']} Site profile: {defaults.top_k}.",
            )
            compress = gr.Checkbox(
                defaults.context_compression,
                label="Context compression",
                info=SETTINGS_HELP["context_compression"],
            )
            reset = gr.Button(
                "Reset to site profile defaults",
                size="sm",
                variant="secondary",
                elem_id="ss-reset-settings",
            )
        pipeline_inputs = [
            rewrite,
            multi,
            hybrid,
            filtering,
            rerank,
            compress,
            top_k,
            min_score,
            min_rerank,
        ]
        default_values = [
            *(getattr(defaults, field) for _, field in PIPELINE_FLAGS),
            defaults.top_k,
            defaults.min_score,
            defaults.min_rerank_score,
        ]
        settings_button.click(lambda: gr.Sidebar(open=True), None, settings_drawer)
        reset.click(lambda: list(default_values), None, pipeline_inputs)

        initial_summary = pipeline_summary_html(defaults, *default_values)
        summaries: list[gr.HTML] = []
        cost = ui_parts.badge(ui_parts.GATEWAY_BADGE, "cost")
        safe = ui_parts.badge(ui_parts.READ_ONLY_BADGE, "safe")

        # Navigation: five areas; every original tab is still there, grouped by the job it does.
        with gr.Tabs(elem_id="ss-nav") as nav:
            # --- Overview (saved runs + store, no gateway) -------------------------------------
            with gr.Tab("Overview", id="overview"):
                overview_load, overview_outputs = build_overview_tab(services, corpus_cache)

            # --- Chat playground --------------------------------------------------------------
            with gr.Tab("Chat playground", id="playground"):
                gr.HTML(
                    ui_parts.page_head(
                        "Chat playground",
                        "Talk to the assistant as a visitor would, then see why it answered: the "
                        "sources it showed, how it searched and the evidence it was given.",
                        [cost],
                    )
                )
                playground_context = gr.HTML(
                    playground_context_html(
                        None, services.settings.qdrant_collection, services.settings.llm_model
                    )
                )
                summaries.append(gr.HTML(initial_summary))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, min_width=340):
                        chatbot = gr.Chatbot(
                            label="Conversation",
                            height=540,
                            placeholder=CHAT_PLACEHOLDER,
                            elem_id="ss-chat",
                            buttons=["copy"],
                        )
                        with gr.Row(equal_height=True):
                            message = gr.Textbox(
                                placeholder=f"Ask anything about {identity.company_name}…",
                                show_label=False,
                                lines=1,
                                max_lines=6,
                                scale=8,
                            )
                            send = gr.Button(
                                "Send", variant="primary", scale=0, min_width=96, elem_id="ss-send"
                            )
                            stop = gr.Button(
                                "Stop",
                                variant="stop",
                                scale=0,
                                min_width=96,
                                visible=False,
                                elem_id="ss-stop",
                            )
                        with gr.Row():
                            retry = gr.Button(
                                "Retry last question",
                                size="sm",
                                variant="secondary",
                                scale=0,
                                elem_id="ss-retry",
                            )
                            new_chat = gr.Button(
                                "New conversation",
                                size="sm",
                                variant="secondary",
                                scale=0,
                                elem_id="ss-new-chat",
                            )
                        gr.Examples(
                            profile.prompts.quick_replies, inputs=message, label="Try a question"
                        )
                    with gr.Column(scale=5, min_width=320):
                        gr.HTML(
                            ui_parts.wrap(
                                ui_parts.card_head(
                                    "Behind the answer",
                                    "diagnostics for the latest message · separate from the conversation",
                                    "activity",
                                )
                            )
                        )
                        with gr.Tabs(elem_classes="ss-subnav"):
                            with gr.Tab("Sources"):
                                sources_panel = gr.HTML(SOURCES_EMPTY)
                            with gr.Tab("Retrieval"):
                                plan_panel = gr.HTML(PLAN_EMPTY)
                            with gr.Tab("Evidence"):
                                context_panel = gr.HTML(CONTEXT_EMPTY, max_height=620)
                        open_full_trace = gr.Button(
                            "Open the full trace in Observability",
                            size="sm",
                            variant="secondary",
                            interactive=False,
                            elem_id="ss-open-trace",
                        )

                busy = ui_parts.wrap(
                    ui_parts.callout(
                        "Working on it…", "Searching the knowledge base and writing the answer.",
                        icon_name="clock",
                    )
                )  # fmt: skip

                async def respond(text: str, history: list, *pipeline):
                    if not text.strip():
                        yield "", history, gr.skip(), gr.skip(), gr.skip(), gr.skip()
                        return
                    prior = [
                        {"role": m["role"], "content": _message_text(m["content"])} for m in history
                    ]
                    history = history + [
                        {"role": "user", "content": text},
                        {"role": "assistant", "content": ""},
                    ]
                    result = TurnResult()
                    trace = (
                        RetrievalTrace(
                            text,
                            source="playground",
                            snippet_chars=services.settings.retrieval_trace_snippet_chars,
                            history_turns=len(prior),
                        )
                        if services.settings.retrieval_trace_enabled
                        else None
                    )
                    history[-1]["content"] = WORKING
                    yield "", history, busy, busy, busy, gr.update(interactive=False)
                    try:
                        async for event in services.assistant.stream_turn(
                            text, prior, settings_from(*pipeline), result, trace=trace
                        ):
                            if event["type"] == "tool" and event["phase"] == "started":
                                history[-1]["content"] = SEARCHING
                                yield "", history, gr.skip(), gr.skip(), gr.skip(), gr.skip()
                            elif event["type"] == "delta":
                                current = history[-1]["content"]
                                placeholder = current in (SEARCHING, WORKING)
                                history[-1]["content"] = ("" if placeholder else current) + event[
                                    "text"
                                ]
                                yield "", history, gr.skip(), gr.skip(), gr.skip(), gr.skip()
                    except asyncio.CancelledError as error:  # Stop: keep the partial trace
                        if trace is not None:
                            trace.fail(error)
                            session_traces.add(trace)
                        raise
                    except Exception as error:  # noqa: BLE001 - shown in the chat, not swallowed
                        if trace is not None:  # keep the partial trace for the trace tabs
                            trace.fail(error)
                            session_traces.add(trace)
                        # Only the error's category is shown: exception text can carry URLs,
                        # keys or provider detail. The redacted detail is in the trace.
                        history[-1]["content"] = (
                            f"**This turn failed** ({error_category(error)}). No answer was "
                            "produced. Open **Observability → Answer observability → Playground** "
                            "to see the stage that failed."
                        )
                        failed = ui_parts.error_state(
                            "This turn failed",
                            f"Category: <b>{escape(error_category(error))}</b>. No answer was "
                            "produced; the full trace shows the stage that failed.",
                        )
                        yield (
                            "", history, failed, failed, failed,
                            gr.update(interactive=trace is not None),
                        )  # fmt: skip
                        return
                    history[-1]["content"] = result.answer
                    plan, context = _format_plan(result), _format_context(result)
                    # Show the answer's diagnostics now; the trace link follows once the
                    # (diagnostic-only) channel re-run below has been recorded.
                    yield "", history, _format_sources(result), plan, context, gr.skip()
                    if trace is not None:
                        # After the answer, outside the request's timings: read-only channel re-run.
                        if services.settings.retrieval_trace_channels:
                            await trace.record_channels(
                                services.store, services.profile.identity.site_id
                            )
                        trace.finish()
                        session_traces.add(trace)
                    yield (
                        "", history, _format_sources(result), plan, context,
                        gr.update(interactive=trace is not None),
                    )  # fmt: skip

                def prepare_retry(history: list):
                    """Drop the last question and its answer, and send the question again."""
                    for index in range(len(history) - 1, -1, -1):
                        if history[index]["role"] == "user":
                            return _message_text(history[index]["content"]), history[:index]
                    raise gr.Error("There is no question to retry yet.", title="Nothing to retry")

                def mark_stopped(history: list):
                    history = list(history)
                    if history and history[-1]["role"] == "assistant":
                        current = _message_text(history[-1]["content"])
                        history[-1] = {
                            "role": "assistant",
                            "content": STOPPED
                            if current in ("", WORKING, SEARCHING)
                            else current + "\n\n*— stopped*",
                        }
                    stopped = ui_parts.empty_state(
                        "Stopped", "The answer was stopped before it finished.", "square", "warn"
                    )
                    return (
                        history,
                        gr.update(visible=True),
                        gr.update(visible=False),
                        stopped,
                        gr.update(interactive=bool(session_traces.items)),
                    )

                turn_inputs = [message, chatbot, *pipeline_inputs]
                turn_outputs = [
                    message, chatbot, sources_panel, plan_panel, context_panel, open_full_trace,
                ]  # fmt: skip
                running = [send, stop]

                def start():
                    return gr.update(visible=False), gr.update(visible=True)

                def finish():
                    return gr.update(visible=True), gr.update(visible=False)

                turns = []
                for trigger in (message.submit, send.click):
                    turn = trigger(start, None, running, show_progress="hidden").then(
                        respond, turn_inputs, turn_outputs, show_progress="hidden"
                    )
                    turn.then(finish, None, running, show_progress="hidden")
                    turns.append(turn)
                retry_turn = (
                    retry.click(prepare_retry, chatbot, [message, chatbot], show_progress="hidden")
                    .success(start, None, running, show_progress="hidden")
                    .then(respond, turn_inputs, turn_outputs, show_progress="hidden")
                )
                retry_turn.then(finish, None, running, show_progress="hidden")
                turns.append(retry_turn)
                stop.click(
                    mark_stopped,
                    chatbot,
                    [chatbot, send, stop, sources_panel, open_full_trace],
                    cancels=turns,
                    show_progress="hidden",
                )
                new_chat.click(
                    lambda: ([], "", SOURCES_EMPTY, PLAN_EMPTY, CONTEXT_EMPTY),
                    None,
                    [chatbot, message, sources_panel, plan_panel, context_panel],
                )

            # --- Quality: saved runs first, then the two runs that call the gateway ----------
            with gr.Tab("Quality", id="quality"):  # noqa: SIM117 - one nav level per line
                with gr.Tabs(elem_id="ss-quality", elem_classes="ss-subnav"):
                    # --- Scorecard: plain-language groups (saved runs only) -------------------
                    with gr.Tab("Scorecard", id="scorecard"):
                        scorecard_load, scorecard_outputs = build_scorecard_tab()
                    # --- Runs & comparison (saved runs only, no gateway) ----------------------
                    with gr.Tab("Runs & comparison", id="runs"):
                        gr.HTML(
                            ui_parts.page_head(
                                "Runs & comparison",
                                "Every saved evaluation run by kind and status. Open any run "
                                "question by question, or compare two runs - errors are kept "
                                "apart from failures.",
                                [safe],
                                crumbs=[("Quality", "quality"), ("Runs & comparison", None)],
                            )
                        )
                        runs_load, runs_outputs, default_comparison = build_runs_tab()
                    # --- Advanced metrics: formulas, baseline comparison, noise bands ---------
                    with gr.Tab("Advanced metrics", id="advanced-metrics"):
                        gr.HTML(
                            ui_parts.page_head(
                                "Advanced metrics",
                                "How each metric is calculated, and every metric of the reference "
                                "runs against the accepted baseline - with sample sizes, noise "
                                "bands, models and the knowledge base each run used.",
                                [safe],
                                crumbs=[("Quality", "quality"), ("Advanced metrics", None)],
                            )
                        )
                        gr.HTML(methodology_html())
                        reference_load, reference_outputs = build_reference_runs(
                            services, corpus_cache
                        )
                    # --- Retrieval evaluation ------------------------------------------------------------
                    with gr.Tab("Retrieval evaluation", id="retrieval-evaluation"):
                        gr.HTML(
                            ui_parts.page_head(
                                "Retrieval evaluation",
                                "Runs every test question through retrieval only - no answer is generated - "
                                "and scores whether the expected pages came back and how high. Test file: "
                                "<code>evaluation/tests.jsonl</code>, or type <code>golden</code> for the "
                                "original golden questions.",
                                [cost],
                                crumbs=[("Quality", "quality"), ("Retrieval evaluation", None)],
                            )
                        )
                        gr.HTML(
                            ui_parts.wrap(
                                ui_parts.callout(
                                    "This run spends AI gateway budget",
                                    "Each question costs query-planning, embedding and reranking "
                                    "calls. The run starts only after you tick the confirmation "
                                    "below, and its results are saved as a new run file.",
                                    "warn",
                                )
                            )
                        )
                        summaries.append(gr.HTML(initial_summary))
                        with gr.Group():
                            with gr.Row(equal_height=True):
                                r_file = gr.Textbox(
                                    str(TEST_FILE.relative_to(TEST_FILE.parents[1])),
                                    label="Test file",
                                )
                                r_limit = gr.Number(0, label="Max tests (0 = all)", precision=0)
                                r_label = gr.Textbox("", label="Run label (optional)")
                            with gr.Row(equal_height=True):
                                r_confirm = gr.Checkbox(
                                    False,
                                    label="I understand this run calls the AI gateway for every question",
                                    scale=3,
                                )
                                r_button = gr.Button(
                                    "Run retrieval evaluation", variant="primary", scale=1
                                )
                        with gr.Row():
                            with gr.Column(scale=1):
                                r_cards = gr.HTML(
                                    ui_parts.empty_state(
                                        "No retrieval run in this session",
                                        "Results appear here when a run finishes and are saved to "
                                        "<code>evaluation/results</code>. Saved runs are in "
                                        "<strong>Quality → Runs &amp; comparison</strong>.",
                                        "chart",
                                    )
                                )
                            with gr.Column(scale=2):
                                r_chart = gr.BarPlot(
                                    x="Category",
                                    y="Average MRR",
                                    title="Average MRR by category",
                                    y_lim=[0, 1],
                                    height=360,
                                )
                        r_table = gr.Dataframe(
                            label="Per question (failures first)", wrap=True, max_height=500
                        )

                        async def run_retrieval(
                            confirmed, path, limit, label, *pipeline, progress=gr.Progress()
                        ):
                            _require_confirmation(confirmed)
                            tests = _load_test_set(path)
                            tests = tests[: int(limit)] if limit else tests
                            settings = settings_from(*pipeline)
                            rows = []
                            sink = [] if services.settings.retrieval_trace_enabled else None
                            evaluate = lambda test: evaluate_retrieval(  # noqa: E731
                                services.retriever, test, settings, trace_sink=sink
                            )
                            async for test, result, fraction in run_concurrently(
                                tests, evaluate, concurrency=4
                            ):
                                rows.append((test, result))
                                progress(fraction, desc=f"Evaluated {len(rows)}/{len(tests)}")
                            summary = summarize_retrieval(rows)
                            saved = save_run(
                                "retrieval", summary, rows, settings, label, concurrency=4
                            )
                            save_traces(saved, sink or [])
                            cards = _cards(
                                [
                                    ("Mean Reciprocal Rank (keywords)", summary["mrr"], "ratio"),
                                    ("nDCG (keywords)", summary["ndcg"], "ratio"),
                                    ("Keyword coverage", summary["keyword_coverage"], "percent"),
                                    ("Page MRR (expected URLs)", summary["url_mrr"], "ratio"),
                                    ("Page hit rate", summary["url_hit_rate"], "percent"),
                                    (
                                        "Refusal accuracy (unanswerable)",
                                        summary["refusal_accuracy"],
                                        "percent",
                                    ),
                                    ("Pass rate", summary["pass_rate"], "percent"),
                                ],
                                f"✓ {summary['tests']} tests · p50 {summary['p50_latency_ms']} ms · "
                                f"p90 {summary['p90_latency_ms']} ms · saved {saved.name}",
                            )
                            by_category = defaultdict(list)
                            for test, result in rows:
                                score = result.mrr if result.mrr is not None else result.url_mrr
                                if score is not None:
                                    by_category[test.category].append(score)
                            chart = pd.DataFrame(
                                [
                                    {"Category": c, "Average MRR": sum(v) / len(v)}
                                    for c, v in by_category.items()
                                ]
                            )
                            table = pd.DataFrame(
                                [
                                    {
                                        "pass": "✅" if r.passed else "❌",
                                        "category": t.category,
                                        "question": t.question,
                                        "MRR": _round(r.mrr),
                                        "nDCG": _round(r.ndcg),
                                        "coverage %": _round(r.keyword_coverage, 0),
                                        "page MRR": _round(r.url_mrr),
                                        "refused": r.refused,
                                        "why it failed": r.reason,
                                        "queries": " | ".join(r.search_queries),
                                        "top results": " | ".join(
                                            row.title for row in r.retrieved[:3]
                                        ),
                                    }
                                    for t, r in sorted(
                                        rows,
                                        key=lambda item: (
                                            item[1].passed,
                                            item[1].mrr or item[1].url_mrr or 0,
                                        ),
                                    )
                                ]
                            )
                            return cards, chart, table

                        # Check the tick first, in its own step: a refusal is one toast,
                        # not an error badge on every result panel.
                        r_button.click(
                            _require_confirmation, [r_confirm], None, show_progress="hidden"
                        ).success(
                            run_retrieval,
                            [r_confirm, r_file, r_limit, r_label, *pipeline_inputs],
                            [r_cards, r_chart, r_table],
                        )

                    # --- Answer evaluation --------------------------------------------------------------
                    with gr.Tab("Answer evaluation", id="answer-evaluation"):
                        gr.HTML(
                            ui_parts.page_head(
                                "Answer evaluation",
                                "Answers every test question with the full pipeline, then an LLM judge "
                                "grades each answer against the reference answer and the retrieved context "
                                "(accuracy, completeness, relevance, groundedness on 1-5).",
                                [cost],
                                crumbs=[("Quality", "quality"), ("Answer evaluation", None)],
                            )
                        )
                        gr.HTML(
                            ui_parts.wrap(
                                ui_parts.callout(
                                    "This run spends AI gateway budget",
                                    "Each question costs one answer and one judge call, on top of "
                                    "retrieval. The run starts only after you tick the "
                                    "confirmation below, and its results are saved as a new run file.",
                                    "warn",
                                )
                            )
                        )
                        summaries.append(gr.HTML(initial_summary))
                        with gr.Group():
                            with gr.Row(equal_height=True):
                                a_file = gr.Textbox(
                                    str(TEST_FILE.relative_to(TEST_FILE.parents[1])),
                                    label="Test file",
                                )
                                a_limit = gr.Number(20, label="Max tests (0 = all)", precision=0)
                                a_label = gr.Textbox("", label="Run label (optional)")
                            with gr.Row(equal_height=True):
                                a_confirm = gr.Checkbox(
                                    False,
                                    label="I understand this run calls the AI gateway for every question",
                                    scale=3,
                                )
                                a_button = gr.Button(
                                    "Run answer evaluation", variant="primary", scale=1
                                )
                        with gr.Row():
                            with gr.Column(scale=1):
                                a_cards = gr.HTML(
                                    ui_parts.empty_state(
                                        "No answer run in this session",
                                        "Results appear here when a run finishes and are saved to "
                                        "<code>evaluation/results</code>. Saved runs are in "
                                        "<strong>Quality → Runs &amp; comparison</strong>.",
                                        "chart",
                                    )
                                )
                            with gr.Column(scale=2):
                                a_chart = gr.BarPlot(
                                    x="Category",
                                    y="Average accuracy",
                                    title="Average accuracy by category",
                                    y_lim=[1, 5],
                                    height=360,
                                )
                        a_table = gr.Dataframe(
                            label="Per question (lowest accuracy first)", wrap=True, max_height=500
                        )

                        async def run_answers(
                            confirmed, path, limit, label, *pipeline, progress=gr.Progress()
                        ):
                            _require_confirmation(confirmed)
                            tests = _load_test_set(path)
                            tests = tests[: int(limit)] if limit else tests
                            settings = settings_from(*pipeline)
                            rows = []
                            sink = [] if services.settings.retrieval_trace_enabled else None
                            evaluate = lambda test: evaluate_answer(  # noqa: E731
                                services.assistant, test, settings, trace_sink=sink
                            )
                            async for test, result, fraction in run_concurrently(
                                tests, evaluate, concurrency=3
                            ):
                                rows.append((test, result))
                                progress(fraction, desc=f"Judged {len(rows)}/{len(tests)}")
                            summary = summarize_answers(rows)
                            saved = save_run(
                                "answers", summary, rows, settings, label, concurrency=3
                            )
                            save_traces(saved, sink or [])
                            cards = _cards(
                                [
                                    (
                                        "Pass rate (accuracy & groundedness ≥ 4)",
                                        summary["pass_rate"],
                                        "percent",
                                    ),
                                    ("Accuracy", summary["accuracy"], "score"),
                                    ("Completeness", summary["completeness"], "score"),
                                    ("Relevance", summary["relevance"], "score"),
                                    ("Groundedness", summary["groundedness"], "score"),
                                    ("Citation hit rate", summary["citation_hit_rate"], "percent"),
                                    (
                                        "Refusal accuracy (unanswerable)",
                                        summary["refusal_accuracy"],
                                        "percent",
                                    ),
                                ],
                                f"✓ {summary['graded']} graded · {summary['errors']} errors · "
                                f"p50 {summary['p50_latency_ms']} ms · saved {saved.name}",
                            )
                            by_category = defaultdict(list)
                            for test, result in rows:
                                if result.evaluation:
                                    by_category[test.category].append(result.evaluation.accuracy)
                            chart = pd.DataFrame(
                                [
                                    {"Category": c, "Average accuracy": sum(v) / len(v)}
                                    for c, v in by_category.items()
                                ]
                            )
                            table = pd.DataFrame(
                                [
                                    {
                                        "pass": "✅" if r.passed else "❌",
                                        "category": t.category,
                                        "question": t.question,
                                        "why it failed": r.reason,
                                        "accuracy": r.evaluation.accuracy if r.evaluation else None,
                                        "completeness": r.evaluation.completeness
                                        if r.evaluation
                                        else None,
                                        "relevance": r.evaluation.relevance
                                        if r.evaluation
                                        else None,
                                        "grounded": r.evaluation.groundedness
                                        if r.evaluation
                                        else None,
                                        "cited right page": r.citation_hit,
                                        "answer": r.answer,
                                        "feedback": r.evaluation.feedback
                                        if r.evaluation
                                        else r.error,
                                    }
                                    for t, r in sorted(
                                        rows,
                                        key=lambda item: (
                                            item[1].evaluation.accuracy if item[1].evaluation else 0
                                        ),
                                    )
                                ]
                            )
                            return cards, chart, table

                        # Check the tick first, in its own step: a refusal is one toast,
                        # not an error badge on every result panel.
                        a_button.click(
                            _require_confirmation, [a_confirm], None, show_progress="hidden"
                        ).success(
                            run_answers,
                            [a_confirm, a_file, a_limit, a_label, *pipeline_inputs],
                            [a_cards, a_chart, a_table],
                        )

            # --- Observability (saved traces only, never re-runs a query) --------------------
            with gr.Tab("Observability", id="observability"):  # noqa: SIM117
                with gr.Tabs(
                    elem_id="ss-observability", elem_classes="ss-subnav"
                ) as observability_tabs:
                    with gr.Tab("Retrieval trace", id=TRACE_TAB_ID):
                        gr.HTML(
                            ui_parts.page_head(
                                "Retrieval trace",
                                "How one question travelled through retrieval, step by step: "
                                "rewriting, searching, fusion, reranking and the passages the "
                                "model finally read. Read from saved traces - nothing is re-run "
                                "and the AI gateway is never called.",
                                [safe],
                                crumbs=[
                                    ("Observability", "observability"),
                                    ("Retrieval trace", None),
                                ],
                            )
                        )
                        trace_load, trace_outputs, trace_controls = build_trace_tab(session_traces)
                    with gr.Tab("Answer observability", id="answer-observability"):
                        gr.HTML(
                            ui_parts.page_head(
                                "Answer observability",
                                "What happened after retrieval: how the context became a prompt, "
                                "how long the model took, provider-reported token usage, which "
                                "sources the answer links to, and where a failure happened. "
                                "Answer text is never stored.",
                                [safe],
                                crumbs=[
                                    ("Observability", "observability"),
                                    ("Answer observability", None),
                                ],
                            )
                        )
                        answer_load, answer_outputs = build_answer_tab(
                            session_traces, observability_tabs, trace_controls
                        )

            # --- Knowledge explorer (store payloads + cached vector map) -------------------------
            with gr.Tab("Knowledge", id="knowledge"):
                knowledge_load, knowledge_outputs = build_knowledge_tab(
                    services, corpus_cache, projection_cache
                )

        # The playground's "full trace" button opens the newest playground turn here.
        def to_trace():
            return (
                gr.Tabs(selected="observability"),
                gr.Tabs(selected=TRACE_TAB_ID),
                *open_trace(PLAYGROUND_SOURCE, None, 0, session_traces),
            )

        open_full_trace.click(
            to_trace,
            None,
            [
                nav,
                observability_tabs,
                trace_controls["source"],
                trace_controls["run"],
                trace_controls["question"],
                trace_controls["message"],
                trace_controls["view"],
            ],
        )

        # Keep every pipeline summary, and the settings button, in step with the drawer.
        def _summary(*values):
            html = pipeline_summary_html(defaults, *values)
            label = settings_button_label(changed_settings(defaults, *values))
            return [html] * len(summaries) + [gr.update(value=label)]

        for control in pipeline_inputs:
            control.change(
                _summary, pipeline_inputs, [*summaries, settings_button], show_progress="hidden"
            )

        async def playground_context_load():
            try:
                corpus = await corpus_cache.get(services.store, identity.site_id)
            except Exception:  # noqa: BLE001 - the bar still names the collection
                corpus = None
            return playground_context_html(
                corpus, services.settings.qdrant_collection, services.settings.llm_model
            )

        ui.load(None, js=ui_parts.THEME_BOOT_JS)
        # Fill the read-only tabs when the page opens. The knowledge base is loaded once
        # (the Overview's counts come from the same cache).
        ui.load(knowledge_load, outputs=knowledge_outputs).then(
            overview_load, outputs=overview_outputs
        ).then(playground_context_load, outputs=playground_context)
        ui.load(runs_load, outputs=runs_outputs).then(*default_comparison)
        ui.load(scorecard_load, outputs=scorecard_outputs)
        ui.load(reference_load, outputs=reference_outputs)
        ui.load(trace_load, outputs=trace_outputs)
        ui.load(answer_load, outputs=answer_outputs)

    return ui


def _require_confirmation(confirmed: bool) -> None:
    """Evaluation runs spend gateway budget: refuse to start one without an explicit tick."""
    if not confirmed:
        raise gr.Error(
            "Tick “I understand this run calls the AI gateway for every question” to start the run.",
            title="Confirmation needed",
        )


def _format_plan(result: TurnResult) -> str:
    """The Retrieval panel: the funnel, the query plan, stage timings and the outcome."""
    retrieval = result.retrieval
    if retrieval is None:
        return ui_parts.wrap(
            ui_parts.callout(
                "No retrieval",
                "The message was small talk, so the knowledge base was not searched.",
                icon_name="message",
            )
        )
    plan = retrieval.plan
    funnel = ui_parts.flow(
        [
            (str(len(plan.search_queries)), "search queries", False),
            (f"{len(retrieval.candidates):,}", "candidates found", False),
            (f"{len(retrieval.chunks):,}", "kept after ranking", False),
            (f"{len(result.used_chunks):,}", "given to the model", True),
        ]
    )
    queries = "".join(f'<div class="ss-query">{escape(q)}</div>' for q in plan.search_queries)
    details = ui_parts.kv(
        [
            ("Searched as", escape(plan.standalone_question)),
            ("Search queries", f'<div class="ss-queries">{queries}</div>'),
            ("Content-type hints", escape(", ".join(plan.content_types) or "none")),
        ]
    )
    timings = "".join(
        f'<tr><td>{escape(stage)}</td><td class="num">{ui_parts.format_ms(ms)}</td></tr>'
        for stage, ms in retrieval.timings_ms.items()
    )
    table = (
        '<div class="ss-table-wrap"><table class="ss-table"><thead><tr><th>Stage</th>'
        f'<th class="num">Time</th></tr></thead><tbody>{timings}</tbody></table></div>'
        if timings
        else ""
    )
    outcome = ""
    if result.outcome == "no_answer":
        outcome = ui_parts.callout(
            "Not answered",
            "Nothing cleared the relevance floors, so the no-answer message was returned "
            "without calling the answering model.",
            "warn",
        )
    return ui_parts.wrap(
        funnel
        + outcome
        + ui_parts.section_title("Query plan")
        + details
        + ui_parts.section_title("Stage timings")
        + table
        + '<p class="ss-small-note">The full trace (dense, sparse, fusion, rerank, exclusions) '
        "opens with the button below.</p>"
    )


def _format_context(result: TurnResult) -> str:
    """The Evidence panel: every passage given to the model, with its scores and source."""
    if result.retrieval is None:
        return ui_parts.wrap(
            ui_parts.callout("Evidence", "No knowledge-base content was used for this message.")
        )
    if not result.used_chunks:
        return ui_parts.wrap(
            ui_parts.callout(
                "Evidence", "No chunk was given to the model for this message.", "warn"
            )
        )
    rerank_help = "Relevance 0-10 from the AI reranker: how well this passage answers the question."
    fused_help = (
        "Fused retrieval score (Reciprocal Rank Fusion of all searches); higher ranks earlier."
    )
    cards = []
    for number, chunk in enumerate(result.used_chunks, start=1):
        tags = [ui_parts.chip(chunk.content_type, "ss-neutral")]
        if chunk.rerank_score is not None:
            tags.append(ui_parts.chip(f"relevance {chunk.rerank_score:.0f}/10", "ss-info"))
        tags.append(ui_parts.chip(f"fused {chunk.retrieval_score:.4f}", "ss-neutral"))
        excerpt = chunk.text[:1200] + ("…" if len(chunk.text) > 1200 else "")
        cards.append(
            f'<div class="ss-source"><div class="h"><span class="num">{number}</span><div style="min-width:0">'
            f'<div class="ttl">{safe_link(chunk.label, chunk.url)}</div></div></div>'
            f'<div class="tags">{"".join(tags)}{ui_parts.tip(rerank_help)}{ui_parts.tip(fused_help)}</div>'
            f'<details><summary>Show the passage</summary><div class="excerpt">{escape(excerpt)}</div></details></div>'
        )
    head = ui_parts.section_title(
        f"Context given to the model ({len(result.used_chunks)} chunks)", "best first"
    )
    return ui_parts.wrap(head + "".join(cards))


def _format_sources(result: TurnResult) -> str:
    """The Sources panel: the citation cards the visitor saw under the answer."""
    if result.retrieval is None:
        return ui_parts.wrap(
            ui_parts.callout("No sources", "Small talk: the knowledge base was not used.")
        )
    if not result.sources:
        return ui_parts.wrap(
            ui_parts.callout(
                "No sources shown",
                "No citation card was shown for this answer"
                + (" (no relevant passage was found)." if result.outcome == "no_answer" else "."),
                "warn" if result.outcome == "no_answer" else "",
            )
        )
    cards = "".join(
        f'<div class="ss-source"><div class="h"><span class="num">{number}</span>'
        f'<div style="min-width:0"><div class="ttl">{safe_link(source.title, source.url)}</div></div></div></div>'
        for number, source in enumerate(result.sources, 1)
    )
    return ui_parts.wrap(
        ui_parts.section_title(
            "Sources shown to the visitor", f"{len(result.sources)} citation card(s)"
        )
        + cards
        + '<p class="ss-small-note">Which of these the answer text actually links to is in the '
        "full trace (Answer observability → Citation mapping).</p>"
    )


def _format_turn(result: TurnResult) -> str:
    """Explain a turn: the plan, the chunks with their scores, and the timings."""
    retrieval = result.retrieval
    if retrieval is None:
        return (
            "### No retrieval\nThe message was small talk, so the knowledge base was not searched."
        )

    lines = ["### 🧭 Query plan", describe_plan(retrieval.plan), ""]
    timings = " · ".join(f"{stage} {ms} ms" for stage, ms in retrieval.timings_ms.items())
    lines.append(
        f"**Candidates:** {len(retrieval.candidates)} → **kept:** {len(retrieval.chunks)}  ({timings})"
    )
    if result.outcome == "no_answer":
        lines.append(
            "\n> ⚠️ Nothing cleared the relevance floors, so the no-answer message was returned "
            "without calling the answering model."
        )
    lines.append("\n### 📚 Context given to the model")
    for number, chunk in enumerate(result.used_chunks, start=1):
        rerank = f"rerank {chunk.rerank_score:.0f}/10 · " if chunk.rerank_score is not None else ""
        link = f" — [{chunk.url}]({chunk.url})" if chunk.url else ""
        lines.append(
            f"<span style='color:#E87500'>**[{number}] {chunk.label}**</span>{link}  \n"
            f"*{chunk.content_type} · {rerank}fused {chunk.retrieval_score:.4f}*\n\n"
            f"{chunk.text[:1200]}{'…' if len(chunk.text) > 1200 else ''}\n"
        )
    return "\n".join(lines)
