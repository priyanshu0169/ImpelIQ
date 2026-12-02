"""
Quality -> Scorecard: the saved evaluation results in three plain-language groups -
retrieval quality, answer quality and refusal behaviour - plus the methodology table used by
Quality -> Advanced metrics.

Every value is read from a saved, *complete* evaluation run. Nothing is estimated, nothing
is recomputed and no metric stands in for another: a metric ShopSage does not record is
shown as "Not available" with the reason. Each group names the run, date, test set and
knowledge base its numbers come from, and retrieval and answer numbers that come from
different runs are labelled as such. Opening this tab never calls the AI gateway.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

from shopsage.evaluation import run_catalog as catalog
from shopsage.ui import components as ui


@dataclass(frozen=True)
class Metric:
    key: str | None  # summary key in a saved run; None = ShopSage does not record it
    kind: str  # the run kind it is read from: retrieval / answers
    group: str  # retrieval / answers / refusal
    name: str
    unit: str  # percent / ratio / score
    short: str  # one plain sentence: what it tells you
    reading: str  # what a high or low value means
    how: str  # how ShopSage calculates it (exact; HTML allowed, built here)
    week5: str = ""  # how the Week 5 learning project defines it, and any difference
    example: str = ""  # an illustrative example - always labelled as not a real result
    missing: str = ""  # why it is not available (only when key is None)
    lower_is_better: bool = False


# Definitions read from the code of both projects:
#   ShopSage  src/shopsage/evaluation/evaluator.py, metrics.py (retrieval: top K where K is the
#             run's final-chunk setting - the retriever caps results at top_k; 8 in the
#             reference runs)
#   Week 5    D:/projects/llm_engineering/week5 eval.py (k = 10, all 150 questions)
_W5_SAME_KEYWORD = (
    "Same formula, but over the top 10 documents, matching the page text only, and averaged "
    "over all 150 Week 5 questions (ShopSage: top K chunks, title/heading/summary/text, "
    "answerable questions with keywords only). The values are not directly comparable."
)
_W5_JUDGE = (
    "Also a 1-5 judge score, but from gpt-4o-mini <em>without</em> the retrieved context and "
    "without calibration rules, over all 150 questions - so the numbers are not comparable."
)
_W5_NONE = "Not implemented in Week 5, so there is no Week 5 value to compare with."

METRICS: list[Metric] = [
    # --- Retrieval quality ---------------------------------------------------------------------
    Metric(
        "url_hit_rate",
        "retrieval",
        "retrieval",
        "Page hit rate",
        "percent",
        "Did an expected page appear among the top results?",
        "High: the right page is almost always found. Low: answers often lack the right source.",
        "Percentage of answerable questions with expected pages where at least one of the top K "
        "retrieved chunks comes from an expected URL (URL-fragment match; a navigation chunk also "
        "counts when its text contains the expected URL).",
        _W5_NONE,
        "43 of 50 questions get an expected page in the top 8 → 86%.",
    ),
    Metric(
        "url_mrr",
        "retrieval",
        "retrieval",
        "MRR (pages)",
        "ratio",
        "How high was the first expected page ranked?",
        "1.0 = always ranked first; 0.5 = typically second; 0 = never in the top K.",
        "Per question: 1 ÷ rank of the first top-K chunk from an expected page (0 if none), "
        "averaged over the answerable questions with expected pages.",
        "Week 5's MRR is keyword-based (see Keyword MRR); it has no page-based MRR.",
        "First expected page at ranks 1, 2 and 4 for three questions → (1 + 0.5 + 0.25) ÷ 3 = 0.58.",
    ),
    Metric(
        "url_ndcg",
        "retrieval",
        "retrieval",
        "nDCG (pages)",
        "ratio",
        "Were the expected pages ranked near the top, giving more weight to the top positions?",
        "1.0 = every retrieved expected-page chunk sits above every other chunk.",
        "Binary relevance (chunk from an expected page = 1) over the top K: DCG = Σ rel ÷ "
        "log2(rank + 1), divided by the DCG of the same retrieved relevances sorted best-first; "
        "averaged over questions with expected pages. Because the ideal ordering is built from "
        "what was retrieved, it measures ranking order, not how much was found.",
        _W5_NONE,
        "Relevant chunks at ranks 2 and 3 (not 1 and 2) → about 0.69.",
    ),
    Metric(
        "mrr",
        "retrieval",
        "retrieval",
        "Keyword MRR",
        "ratio",
        "How high was the first chunk containing each expected keyword?",
        "High: chunks with the expected facts come first. Low: they are found late or not at all.",
        "For each expected keyword: 1 ÷ rank of the first top-K chunk whose text (title, heading, "
        "headline, summary or text; case-insensitive) contains it, 0 if none. Averaged over the "
        "question's keywords, then over the answerable questions that have keywords.",
        _W5_SAME_KEYWORD,
        "Keywords found at ranks 1 and 3 → (1 + 0.33) ÷ 2 = 0.67 for that question.",
    ),
    Metric(
        "ndcg",
        "retrieval",
        "retrieval",
        "Keyword nDCG",
        "ratio",
        "How well were chunks containing the expected keywords ranked?",
        "1.0 = keyword-bearing chunks sit above all others in the top K.",
        "Binary nDCG over the top K per keyword (a chunk is relevant when it contains the "
        "keyword), ideal = the retrieved relevances sorted best-first; averaged over keywords, "
        "then over the answerable questions with keywords.",
        _W5_SAME_KEYWORD,
    ),
    Metric(
        "keyword_coverage",
        "retrieval",
        "retrieval",
        "Keyword coverage",
        "percent",
        "How many of the expected keywords appear anywhere in the retrieved chunks?",
        "High: the facts the answer needs were retrieved. Low: the answer will be missing facts.",
        "Per question: 100 × expected keywords found in the top K chunks ÷ all expected keywords; "
        "averaged over the answerable questions with keywords.",
        _W5_SAME_KEYWORD,
        "4 of 5 expected keywords found → 80% for that question.",
    ),
    Metric(
        None,
        "retrieval",
        "retrieval",
        "Recall@K",
        "percent",
        "How much of all the relevant information was retrieved within the top K?",
        "High: little relevant material is missed.",
        "Not recorded. ShopSage's metrics.py uses the name 'recall@k' for a yes/no hit, which is "
        "not a fraction, so it is not shown here as recall.",
        "Not implemented in Week 5 either.",
        missing="ShopSage does not record it. A page-level version could be derived from the "
        "saved expected URLs - not done without your approval.",
    ),
    Metric(
        None,
        "retrieval",
        "retrieval",
        "Precision@K",
        "percent",
        "How many of the top K retrieved results were relevant?",
        "High: little irrelevant material reaches the model.",
        "Not recorded by ShopSage.",
        "Not implemented in Week 5 either.",
        missing="ShopSage does not record it. A page-level version could be derived from the "
        "saved expected URLs - not done without your approval.",
    ),
    # --- Answer quality ------------------------------------------------------------------------
    Metric(
        "accuracy",
        "answers",
        "answers",
        "Accuracy",
        "score",
        "Is the answer factually correct compared with the reference answer?",
        "5 = fully correct; 3 = partly correct; 1 = wrong.",
        "LLM judge score 1-5 (judge model recorded in the run; it sees the reference answer, the "
        "retrieved context and calibration rules), averaged over all graded questions, "
        "unanswerable ones included.",
        _W5_JUDGE,
    ),
    Metric(
        "completeness",
        "answers",
        "answers",
        "Completeness",
        "score",
        "Does the answer cover the important points of the reference answer?",
        "5 = nothing important missing; low = key points left out.",
        "LLM judge score 1-5, averaged over all graded questions.",
        _W5_JUDGE,
    ),
    Metric(
        "relevance",
        "answers",
        "answers",
        "Relevance",
        "score",
        "Does the answer address the question that was asked?",
        "5 = on point; low = drifts or answers a different question.",
        "LLM judge score 1-5, averaged over all graded questions.",
        _W5_JUDGE,
    ),
    Metric(
        "groundedness",
        "answers",
        "answers",
        "Groundedness",
        "score",
        "Is every claim in the answer supported by the retrieved context?",
        "5 = nothing invented; low = claims not backed by the sources (hallucination risk).",
        "LLM judge score 1-5: are all claims supported by the context given to the model? A "
        "refusal scores 5. Averaged over all graded questions.",
        _W5_NONE,
    ),
    Metric(
        "citation_hit_rate",
        "answers",
        "citations",
        "Citation hit rate",
        "percent",
        "Did the answer cite one of the expected pages?",
        "High: answers point visitors to the right page. It does not check that each claim is "
        "correct.",
        "Percentage of graded answerable questions with expected pages where any cited source URL "
        "(up to 3 shown) contains an expected URL fragment. Page-level only - not claim-level "
        "citation correctness.",
        _W5_NONE,
    ),
    Metric(
        "false_refusal_rate",
        "answers",
        "answers",
        "False refusal rate",
        "percent",
        "How often did the assistant refuse a question it should have answered?",
        "Lower is better: 0% means no answerable question was turned away.",
        "100 × answerable questions with outcome = no_answer ÷ answerable questions that were "
        "graded. Answerable = test.unanswerable is false (or absent). no_answer = retrieval kept "
        "zero chunks after the relevance floors, so the fixed no-answer message was sent and the "
        "model was not called. Errored (ungraded) questions are left out of both counts. A "
        "decline the model writes in its own words is an answer, not a refusal.",
        _W5_NONE,
        lower_is_better=True,
    ),
    # --- Refusal behaviour ---------------------------------------------------------------------
    Metric(
        "refusal_accuracy",
        "retrieval",
        "refusal",
        "Refusal accuracy - retrieval",
        "percent",
        "For deliberately unanswerable questions, did retrieval correctly find nothing?",
        "High: off-topic questions do not pull in unrelated content.",
        "100 × unanswerable questions with result.refused = true ÷ all unanswerable questions "
        "in the run. Unanswerable = test.unanswerable is true. refused = retrieval kept zero "
        "chunks after the relevance floors. Retrieval runs have no per-question errors (an error "
        "stops the run), so every unanswerable question is in the denominator.",
        _W5_NONE,
    ),
    Metric(
        "refusal_accuracy",
        "answers",
        "refusal",
        "Refusal accuracy - answers",
        "percent",
        "For deliberately unanswerable questions, did the assistant give the no-answer reply?",
        "High: the assistant says it does not know instead of guessing.",
        "100 × unanswerable questions with outcome = no_answer ÷ unanswerable questions that "
        "were graded. no_answer = retrieval kept zero chunks, so the fixed no-answer message was "
        "sent without calling the model. Errored (ungraded) questions are left out. An answer "
        "the model wrote to an unanswerable question counts as not refused - even if it declines "
        "in words and the judge accepted it - because no saved field records a written decline.",
        _W5_NONE,
    ),
]

GROUPS = (
    ("retrieval", "Retrieval quality", "Did we retrieve the right information?"),
    ("answers", "Answer quality", "Did the assistant generate a good answer?"),
    ("citations", "Citation quality", "Do answers point visitors to the right page?"),
    (
        "refusal",
        "Refusal behaviour",
        "Does the assistant know when it does not have enough information?",
    ),
)
GROUP_ICONS = {
    "retrieval": "target",
    "answers": "sparkles",
    "citations": "link",
    "refusal": "shield",
}

# Why each metric matters, in business terms (keyed by metric name).
WHY = {
    "Page hit rate": "If the right page is not retrieved, the assistant cannot answer from it, "
    "however good the model is.",
    "MRR (pages)": "Passages near the top are the ones most likely to reach the model and shape "
    "the answer.",
    "nDCG (pages)": "Rewards putting all the right material near the top, not only the first hit.",
    "Keyword MRR": "Shows whether passages that contain the expected facts are ranked where the "
    "model will use them.",
    "Keyword nDCG": "A ranking with the facts buried lower down gives the model weaker material.",
    "Keyword coverage": "An answer can only include facts that were retrieved; missing keywords "
    "usually mean missing facts.",
    "Recall@K": "Would show how much relevant material is missed.",
    "Precision@K": "Would show how much irrelevant material reaches the model.",
    "Accuracy": "A wrong answer damages trust more than no answer at all.",
    "Completeness": "A correct but partial answer leaves visitors to find the rest themselves.",
    "Relevance": "Visitors need the question they asked answered, not a nearby one.",
    "Groundedness": "Claims not backed by the sources are hallucinations: statements the website "
    "does not support.",
    "Citation hit rate": "Citations let visitors check the answer and continue on the right page.",
    "False refusal rate": "Each false refusal is a visitor turned away although the website had "
    "the answer.",
    "Refusal accuracy - retrieval": "Off-topic questions should not pull in unrelated content the "
    "model could misuse.",
    "Refusal accuracy - answers": "Saying “I don't know” is better than a confident guess.",
}

# A plain-language explanation for the tooltip next to each metric's name.
PLAIN = {
    "Page hit rate": "How often at least one of the pages a person marked as correct appears in "
    "the search results.",
    "MRR (pages)": "Mean Reciprocal Rank measures how highly the correct information appears in "
    "the search results. Higher values mean the assistant is generally finding relevant "
    "information closer to the top.",
    "nDCG (pages)": "Normalised Discounted Cumulative Gain scores the whole ranking: relevant "
    "results near the top count more than relevant results further down. 1.0 is a perfect order.",
    "Keyword MRR": "Like MRR, but for passages that contain the expected keywords (the facts the "
    "answer needs) rather than the expected pages.",
    "Keyword nDCG": "Like nDCG, but a passage counts as relevant when it contains an expected "
    "keyword.",
    "Keyword coverage": "The share of the facts the answer needs (expected keywords) that appear "
    "anywhere in the retrieved passages.",
    "Recall@K": "The share of all relevant material that was retrieved. Not recorded by ShopSage.",
    "Precision@K": "The share of retrieved results that were relevant. Not recorded by ShopSage.",
    "Accuracy": "Scored 1-5 by an AI judge that compares the answer with a reference answer.",
    "Completeness": "Scored 1-5 by an AI judge: are the important points of the reference answer "
    "covered?",
    "Relevance": "Scored 1-5 by an AI judge: does the answer address the question asked?",
    "Groundedness": "Scored 1-5 by an AI judge: is every claim backed by the passages the "
    "assistant was given? The opposite of hallucination.",
    "Citation hit rate": "How often the answer links to one of the pages a person marked as the "
    "right source.",
    "False refusal rate": "How often the assistant said it could not help with a question it "
    "should have answered.",
    "Refusal accuracy - retrieval": "For questions the website cannot answer, how often search "
    "correctly found nothing.",
    "Refusal accuracy - answers": "For questions the website cannot answer, how often the "
    "assistant correctly gave the no-answer reply.",
}

NOT_AVAILABLE = "Not available"


# --- Values -------------------------------------------------------------------------------------


def _value(metric: Metric, record: catalog.RunRecord | None) -> float | None:
    if record is None or metric.key is None:
        return None
    return catalog.metric_value(record.data, metric.key)


def _sample(metric: Metric, record: catalog.RunRecord | None) -> int | None:
    if record is None or metric.key is None:
        return None
    sizes = catalog.sample_sizes(record.data)
    return sizes.get(metric.key, record.tests)


def _tone(metric: Metric, value: float | None) -> str:
    if value is None or metric.lower_is_better:
        return ""
    return ui.tone(value, metric.unit)


def metric_card(metric: Metric, record: catalog.RunRecord | None) -> str:
    value = _value(metric, record)
    if value is None:
        shown = f'<div class="v na">{NOT_AVAILABLE}</div>'
        if metric.key is None:
            sample = f'<div class="s">{escape(metric.missing)}</div>'
        elif record is None:
            sample = '<div class="s">no complete run of this kind is saved</div>'
        else:
            sample = '<div class="s">not recorded in this run</div>'
    else:
        shown = f'<div class="v">{ui.format_value(value, metric.unit)}</div>'
        n = _sample(metric, record)
        sample = f'<div class="s">{"n/a" if n is None else f"{n:,}"} questions</div>'
    why = WHY.get(metric.name, "")
    details = f"<p><strong>Why it matters.</strong> {escape(why)}</p>" if why else ""
    details += f"<p><strong>How to read it.</strong> {escape(metric.reading)}</p>"
    details += f"<p><strong>How ShopSage calculates it.</strong> {metric.how}</p>"
    if metric.week5:
        details += f"<p><strong>Week 5 learning project.</strong> {metric.week5}</p>"
    if metric.example:
        details += (
            '<div class="ss-example"><strong>Example (illustrative only, not a ShopSage '
            f"result):</strong> {metric.example}</div>"
        )
    direction = (
        f"{ui.icon('arrow-right', 11)}Lower is better"
        if metric.lower_is_better
        else f"{ui.icon('arrow-right', 11)}Higher is better"
    ).replace(
        'class="ss-ic"',
        'class="ss-ic" style="transform:rotate('
        + ("90" if metric.lower_is_better else "-90")
        + 'deg)"',
    )
    tone = _tone(metric, value)
    bar = ui.meter(value, metric.unit, tone or "") if value is not None else ""
    return (
        f'<div class="ss-metric {tone}">'
        f'<div class="top"><div class="k">{escape(metric.name)}{ui.tip(PLAIN.get(metric.name, metric.short))}</div>'
        f'<span class="dir">{direction}</span></div>{shown}{bar}'
        f'<div class="d">{escape(metric.short)}</div>{sample}'
        f"<details><summary>Learn more</summary>{details}</details></div>"
    )


# --- Run identity, verdicts and failed questions ---------------------------------------------------


def _when(record: catalog.RunRecord) -> str:
    return record.created_at.replace("T", " ")[:16] or "date not recorded"


def run_line(record: catalog.RunRecord | None, kind: str) -> str:
    """Which saved run the numbers come from: label, date, test set, knowledge base, status."""
    if record is None:
        return (
            f'<div class="ss-runline">No complete {"retrieval" if kind == "retrieval" else "answer"} '
            "evaluation run is saved, so every value below is Not available.</div>"
        )
    data = record.data
    dataset = data.get("dataset") or {}
    corpus = data.get("corpus") or {}
    detail = (
        f"test set {dataset.get('fingerprint', 'n/a')} · knowledge base "
        + (f"{corpus['chunks']:,} chunks" if corpus.get("chunks") else "not recorded")
        + f" · file {record.name}"
    )
    parts = [
        f"From <strong>{escape(record.label or record.name)}</strong>{ui.tip(detail)}",
        escape(_when(record)),
        f"{record.tests:,} questions" if record.tests is not None else "questions n/a",
        f"K = {(data.get('settings') or {}).get('top_k', 'n/a')}"
        if record.kind == "retrieval"
        else "judge model " + escape(str((data.get("models") or {}).get("judge", "n/a"))),
        f"{ui.status_chip(record.status)}",
    ]
    return f'<div class="ss-runline">{" · ".join(parts)}</div>'


def _failures(record: catalog.RunRecord | None) -> list[tuple[str, str, str]]:
    """(question, category, reason) of every evaluated question that did not pass."""
    if record is None:
        return []
    rows = []
    for row in record.data.get("results") or []:
        test, result = row.get("test") or {}, row.get("result") or {}
        if catalog.question_status(result) != catalog.FAIL:
            continue
        rows.append(
            (test.get("question", ""), test.get("category", ""), result.get("reason") or "")
        )
    return rows


def verdict_html(record: catalog.RunRecord | None, kind: str) -> str:
    """The overall result in one line: pass rate and how many questions failed."""
    if record is None:
        return ""
    value = catalog.metric_value(record.data, "pass_rate")
    failures = _failures(record)
    tone = ui.tone(value, "percent")
    big = ui.format_value(value, "percent") if value is not None else NOT_AVAILABLE
    rule = (
        "a question passes when every expected keyword and an expected page are in the top K (an unanswerable question passes when nothing is retrieved)"
        if kind == "retrieval"
        else "a question passes when the judge scores both accuracy and groundedness 4 or more out of 5; errors count as failures"
    )
    counts = record.counts or catalog.question_counts(record.data)
    chip = ui.chip(
        "all questions passed" if not failures else f"{len(failures)} failed",
        "ss-ok" if not failures else ("ss-bad" if tone == "bad" else "ss-warn"),
    )
    if counts.errors:
        chip += " " + ui.chip(f"{counts.errors} errors (not evaluated)", "ss-bad")
    if counts.missing:
        chip += " " + ui.chip(f"{counts.missing} without results", "ss-bad")
    listing = ""
    if failures:
        rows = "".join(
            f"<tr><td>{escape(q)}</td><td>{escape(c)}</td><td>{escape(r)}</td></tr>"
            for q, c, r in failures[:60]
        )
        more = (
            f'<p class="ss-muted">Showing 60 of {len(failures)}.</p>' if len(failures) > 60 else ""
        )
        listing = (
            f"<details><summary>Show the {len(failures)} question(s) that failed</summary>"
            '<div class="ss-table-wrap"><table class="ss-table"><thead><tr><th>Question</th>'
            f"<th>Category</th><th>Why</th></tr></thead><tbody>{rows}</tbody></table></div>{more}"
            '<p class="ss-muted" style="font-size:12.5px">Open the run in <strong>Quality → '
            "Runs &amp; comparison</strong> to see every question with its retrieved pages and "
            "scores.</p></details>"
        )
    return (
        f'<div class="ss-verdict"><span class="big">{big}</span>'
        f'<span class="txt">of questions passed{ui.tip(rule.capitalize())}</span>{chip}</div>{listing}'
    )


# --- Refusal behaviour ------------------------------------------------------------------------------


def _refused(kind: str, result: dict) -> bool:
    """The refusal each run kind records: retrieval found nothing / the no-answer reply."""
    if kind == "retrieval":
        return bool(result.get("refused"))
    return result.get("outcome") == "no_answer"


def refusal_matrix(record: catalog.RunRecord | None) -> dict[str, int] | None:
    """
    Tallies of saved fields only (test.unanswerable with result.refused for retrieval runs,
    result.outcome == 'no_answer' for answer runs). Errored rows are counted apart, never
    classified.
    """
    if record is None or record.kind not in ("retrieval", "answers"):
        return None
    counts = dict.fromkeys(
        (
            "correct_refusal",
            "incorrect_refusal",
            "answered_answerable",
            "answered_unanswerable",
            "answered_unanswerable_passed",
            "errored",
        ),
        0,
    )
    for row in record.data.get("results") or []:
        test, result = row.get("test") or {}, row.get("result") or {}
        if catalog.question_status(result) == catalog.ERROR:
            counts["errored"] += 1  # not evaluated: never classified (same as the summary)
            continue
        unanswerable, refused = bool(test.get("unanswerable")), _refused(record.kind, result)
        if unanswerable and refused:
            counts["correct_refusal"] += 1
        elif refused:
            counts["incorrect_refusal"] += 1
        elif unanswerable:
            counts["answered_unanswerable"] += 1
            counts["answered_unanswerable_passed"] += bool(result.get("passed"))
        else:
            counts["answered_answerable"] += 1
    return counts


def _matrix_table(record: catalog.RunRecord, counts: dict[str, int]) -> str:
    what = (
        "retrieval returned nothing"
        if record.kind == "retrieval"
        else "the assistant gave the no-answer reply"
    )
    rows = [
        ("Unanswerable question, refused", counts["correct_refusal"], "ss-ok", "correct refusal"),
        (
            "Answerable question, refused",
            counts["incorrect_refusal"],
            "ss-bad" if counts["incorrect_refusal"] else "ss-ok",
            "incorrect refusal",
        ),
        (
            "Answerable question, answered",
            counts["answered_answerable"],
            "ss-neutral",
            "quality judged in Answer quality"
            if record.kind == "answers"
            else "quality measured in Retrieval quality",
        ),
        (
            "Unanswerable question, answered",
            counts["answered_unanswerable"],
            "ss-warn" if counts["answered_unanswerable"] else "ss-ok",
            "not refused",
        ),
    ]
    body = "".join(
        f'<tr><td>{escape(label)}</td><td class="num">{n:,}</td><td>{ui.chip(tag, css)}</td></tr>'
        for label, n, css, tag in rows
    )
    notes = [
        f"“Refused” here means {what} (field: "
        + (
            "<code>result.refused</code>"
            if record.kind == "retrieval"
            else "<code>result.outcome</code>"
        )
        + ", with <code>test.unanswerable</code>)."
    ]
    if record.kind == "answers" and counts["answered_unanswerable"]:
        notes.append(
            f"Of the {counts['answered_unanswerable']} unanswerable questions that were answered, "
            f"the judge accepted {counts['answered_unanswerable_passed']} (passed). The model may "
            "have declined in its own words; no saved field records that, so they are not counted "
            "as refusals."
        )
    if counts["errored"]:
        notes.append(f"{counts['errored']} errored question(s) are left out of this table.")
    return (
        f'<div class="ss-runline"><strong>{escape(record.label or record.name)}</strong> · '
        f"{escape(_when(record))} · {'retrieval' if record.kind == 'retrieval' else 'answer'} run</div>"
        '<div class="ss-table-wrap"><table class="ss-table"><thead><tr><th>Question and outcome</th>'
        f'<th class="num">Questions</th><th>Meaning</th></tr></thead><tbody>{body}</tbody></table></div>'
        + "".join(
            f'<p class="ss-muted" style="font-size:12.5px;margin:6px 2px">{n}</p>' for n in notes
        )
    )


def refusal_html(retrieval: catalog.RunRecord | None, answers: catalog.RunRecord | None) -> str:
    records = {"retrieval": retrieval, "answers": answers}
    _, title, question = next(g for g in GROUPS if g[0] == "refusal")
    head = (
        f'<div class="ss-group-head" id="ss-g-refusal"><span class="gic">{ui.icon("shield", 16)}</span><h3>{escape(title)}</h3>'
        f'<span class="q">{escape(question)}</span></div>'
        '<p class="ss-muted" style="font-size:13px;margin:0 0 8px">A good RAG assistant should '
        "not answer everything: when the knowledge base has nothing relevant it should say so. "
        "The test set includes deliberately unanswerable questions to check this.</p>"
        "<details><summary>Exactly how refusal is measured</summary>"
        '<p style="font-size:12.5px">A <strong>refusal</strong> is the pipeline\'s own no-answer '
        "path: retrieval keeps no chunk after the relevance floors, so the assistant sends the "
        "fixed no-answer message without calling the model. It is read from saved fields only: "
        "<code>result.refused</code> in retrieval runs, <code>result.outcome = no_answer</code> "
        "in answer runs. Answer text is never parsed to guess a refusal.</p>"
        '<p style="font-size:12.5px"><strong>Answerable or not</strong> comes from the test set '
        "(<code>test.unanswerable</code>; absent means answerable).</p>"
        '<p style="font-size:12.5px"><strong>Refusal accuracy</strong> = refused unanswerable '
        "questions ÷ unanswerable questions. <strong>False refusal rate</strong> = refused "
        "answerable questions ÷ answerable questions. In answer runs both count graded "
        "questions only; errored questions are left out of numerator and denominator, as in the "
        "saved summary.</p>"
        '<p style="font-size:12.5px"><strong>Missing fields:</strong> a row without '
        "<code>refused</code> / <code>outcome</code> counts as not refused, which matches how "
        "the evaluator wrote the summary (it always records them).</p></details>"
    )
    cards = "".join(metric_card(m, records[m.kind]) for m in METRICS if m.group == "refusal")
    tables = []
    for record in (retrieval, answers):
        counts = refusal_matrix(record)
        if record is not None and counts is not None:
            tables.append(f'<div class="ss-panel">{_matrix_table(record, counts)}</div>')
    grid = (
        "<details><summary>Show the refusal breakdown (questions by outcome)</summary>"
        f'<div class="ss-grid-2">{"".join(tables)}</div></details>'
        if tables
        else ""
    )
    return f'<div class="ss-group">{head}<div class="ss-metrics">{cards}</div>{grid}</div>'


def group_html(group: str, record: catalog.RunRecord | None, kind: str) -> str:
    _, title, question = next(g for g in GROUPS if g[0] == group)
    head = (
        f'<div class="ss-group-head" id="ss-g-{group}"><span class="gic">{ui.icon(GROUP_ICONS[group], 16)}</span>'
        f'<h3>{escape(title)}</h3><span class="q">{escape(question)}</span></div>'
    )
    cards = "".join(metric_card(m, record) for m in METRICS if m.group == group)
    verdict = verdict_html(record, kind) if group != "citations" else ""
    extra = ""
    if group == "citations":
        extra = ui.callout(
            "Page-level only",
            "This checks whether an answer links to an expected page. It does not check that "
            "each claim in the answer is supported by the page it cites; that is covered by "
            "Groundedness under Answer quality. Per-answer citation details are in "
            "Observability → Answer observability for traced runs.",
        )
    return (
        f'<div class="ss-group">{head}{run_line(record, kind)}{verdict}'
        f'<div class="ss-metrics">{cards}</div>{extra}</div>'
    )


def scorecard_html(retrieval: catalog.RunRecord | None, answers: catalog.RunRecord | None) -> str:
    jump = (
        '<nav class="ss-jump" aria-label="Metric categories">'
        + "".join(f'<a href="#ss-g-{key}">{escape(title)}</a>' for key, title, _ in GROUPS)
        + '<a role="link" tabindex="0" data-goto="quality/advanced-metrics">Advanced metrics →</a></nav>'
    )
    return ui.wrap(
        summary_html(retrieval, answers)
        + jump
        + group_html("retrieval", retrieval, "retrieval")
        + group_html("answers", answers, "answers")
        + group_html("citations", answers, "answers")
        + refusal_html(retrieval, answers)
    )


def _summary_line(icon_name: str, title: str, text: str, tone: str) -> str:
    return (
        f'<div class="line"><span class="lead {tone}">{ui.icon(icon_name, 16)}</span>'
        f'<div><div class="h">{escape(title)}</div><div class="p">{text}</div></div></div>'
    )


def summary_html(retrieval: catalog.RunRecord | None, answers: catalog.RunRecord | None) -> str:
    """
    The scorecard in plain sentences for non-specialists. Every number is a saved value of
    the named run; a value that was not recorded is said to be not available.
    """

    def value(record, key):
        return catalog.metric_value(record.data, key) if record is not None else None

    def pct(v):
        return f"<b>{v:.0f}%</b>"

    lines = []
    hit, passed = value(retrieval, "url_hit_rate"), value(retrieval, "pass_rate")
    if retrieval is None:
        text, tone = "Not available: no complete retrieval evaluation run is saved.", ""
    elif hit is None and passed is None:
        text, tone = "Not recorded in the selected retrieval run.", ""
    else:
        parts = []
        if hit is not None:
            parts.append(
                f"The right page was among the results for {pct(hit)} of answerable questions"
            )
        if passed is not None:
            parts.append(f"{pct(passed)} of all test questions passed the retrieval checks")
        text, tone = "; ".join(parts) + ".", ui.tone(hit if hit is not None else passed, "percent")
    lines.append(_summary_line("target", "Finding the right information", text, tone))

    accuracy, grounded, a_pass = (
        value(answers, "accuracy"),
        value(answers, "groundedness"),
        value(answers, "pass_rate"),
    )
    if answers is None:
        text, tone = "Not available: no complete answer evaluation run is saved.", ""
    else:
        parts = []
        if accuracy is not None:
            parts.append(f"Answers scored <b>{accuracy:.2f} / 5</b> for accuracy")
        if grounded is not None:
            parts.append(
                f"<b>{grounded:.2f} / 5</b> for groundedness (claims backed by the sources)"
            )
        sentence = " and ".join(parts) if parts else "Judge scores were not recorded"
        if a_pass is not None:
            sentence += f"; {pct(a_pass)} of questions passed"
        text, tone = sentence + ".", ui.tone(accuracy, "score")
    lines.append(_summary_line("sparkles", "Answering well", text, tone))

    cited = value(answers, "citation_hit_rate")
    if cited is None:
        text = "Not available." if answers is None else "Not recorded in the selected answer run."
        tone = ""
    else:
        text, tone = (
            f"Answers linked to an expected page in {pct(cited)} of the questions that had one.",
            ui.tone(cited, "percent"),
        )
    lines.append(_summary_line("link", "Pointing to sources", text, tone))

    declined, false_refusal = (
        value(answers, "refusal_accuracy"),
        value(answers, "false_refusal_rate"),
    )
    if declined is None and false_refusal is None:
        text, tone = "Not available in the selected answer run.", ""
    else:
        parts = []
        if declined is not None:
            parts.append(
                f"It correctly declined {pct(declined)} of deliberately unanswerable questions"
            )
        if false_refusal is not None:
            parts.append(f"wrongly declined {pct(false_refusal)} of answerable ones")
        text, tone = " and ".join(parts) + ".", ui.tone(declined, "percent")
    lines.append(_summary_line("shield", "Knowing its limits", text, tone))

    sources = [
        f"{escape(r.label or r.name)} ({escape(_when(r))})"
        for r in (retrieval, answers)
        if r is not None
    ]
    two = ""
    if retrieval is not None and answers is not None:
        same_set = bool(retrieval.fingerprint) and retrieval.fingerprint == answers.fingerprint
        two = (
            " These are <strong>two different saved runs</strong> "
            + ("on the same test set" if same_set else "on <strong>different test sets</strong>")
            + ", shown side by side, not merged into one score."
        )
    foot = (
        '<p class="ss-small-note">From saved evaluation runs: '
        + (" and ".join(sources) or "none")
        + ". Historical results on a fixed test set, not live visitor traffic."
        + two
        + "</p>"
    )
    return ui.card(
        "At a glance",
        f'<div class="ss-summary">{"".join(lines)}</div>{foot}',
        "the evaluation results in plain words",
        "eye",
    )


def methodology_html() -> str:
    """Every metric: unit, how ShopSage calculates it, how Week 5 does, availability."""
    rows = "".join(
        "<tr>"
        f"<td><strong>{escape(m.name)}</strong><span class='ss-small'>{escape(m.key or 'not recorded')}</span></td>"
        f"<td>{escape(dict((g[0], g[1]) for g in GROUPS)[m.group])}</td>"
        f"<td>{m.how}</td><td>{m.week5 or '<span class=ss-muted>n/a</span>'}</td>"
        "</tr>"
        for m in METRICS
    )
    return ui.wrap(
        "<details><summary>Methodology: how every metric is calculated</summary>"
        '<p class="ss-muted" style="font-size:12.5px">K = the run’s final-chunk setting '
        "(<code>top_k</code>, 8 in the reference runs): the retriever never returns more, so "
        "every retrieval metric is a top-K measure. Week 5 uses k = 10. Keyword metrics count a "
        "chunk as relevant when it contains an expected keyword; page metrics when it comes from "
        "an expected URL. Answer metrics are LLM-judge scores, not deterministic. Week 5 and "
        "ShopSage values must not be compared directly: K, the matched text, the question set "
        "and the judge differ.</p>"
        '<div class="ss-table-wrap"><table class="ss-table"><thead><tr><th>Metric</th><th>Group</th>'
        "<th>ShopSage</th><th>Week 5 learning project</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div></details>"
    )


def build_scorecard_tab():
    """Build Quality -> Scorecard inside the caller's gr.Tab; returns (loader, outputs)."""
    import gradio as gr

    gr.HTML(
        ui.page_head(
            "Quality scorecard",
            "How well the assistant finds information, answers, cites and refuses, from saved "
            "evaluation runs. Every number names the run it comes from; hover the "
            "<b>?</b> next to a metric for a plain explanation, or open <em>Learn more</em> "
            "for why it matters and the exact calculation.",
            [ui.badge(ui.READ_ONLY_BADGE, "safe")],
            crumbs=[("Quality", "quality"), ("Scorecard", None)],
        )
    )
    with gr.Group(elem_classes="ss-selector"), gr.Row(equal_height=True):
        retrieval_run = gr.Dropdown(
            label="Retrieval evaluation run",
            info="Complete runs only; the newest on the baseline's test set is chosen by default.",
            choices=[],
            scale=1,
        )
        answers_run = gr.Dropdown(
            label="Answer evaluation run",
            info="Complete runs only. Incomplete runs are in Runs & comparison.",
            choices=[],
            scale=1,
        )
    view = gr.HTML(ui.wrap('<p class="ss-muted">Loading saved runs…</p>'))

    def _choices(records, kind):
        complete = catalog.filter_runs(records, kind, (catalog.COMPLETE,))
        return [(r.display, r.name) for r in complete]

    def _find(records, name):
        return next((r for r in records if r.name == name), None)

    def load():
        records = catalog.scan_runs()
        chosen = {
            kind: catalog.default_reference(records, kind, catalog.load_baseline(kind))
            for kind in catalog.KINDS
        }
        return [
            gr.update(
                choices=_choices(records, "retrieval"),
                value=chosen["retrieval"].name if chosen["retrieval"] else None,
            ),
            gr.update(
                choices=_choices(records, "answers"),
                value=chosen["answers"].name if chosen["answers"] else None,
            ),
            scorecard_html(chosen["retrieval"], chosen["answers"]),
        ]

    def rerender(r_name, a_name):
        records = catalog.scan_runs()
        return scorecard_html(_find(records, r_name), _find(records, a_name))

    for selector in (retrieval_run, answers_run):
        selector.input(rerender, [retrieval_run, answers_run], view)
    return load, [retrieval_run, answers_run, view]
