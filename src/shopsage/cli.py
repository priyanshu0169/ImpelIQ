"""
Command line interface:  `shopsage <command>`  (or  `uv run shopsage <command>`).

    serve            run the API + admin UI (http://localhost:3100)
    ui               run only the admin dashboard (opens a browser)
    ingest           crawl the website, save a snapshot, and (re)build the knowledge base
    crawl            crawl and save a snapshot only (no LLM, no Qdrant - safe while serving)
    index            (re)build the knowledge base from a saved snapshot (no crawling)
    snapshots        list the saved crawl snapshots
    export           write the stored chunks out as readable markdown files
    preview          dry-run a crawl: show what would be ingested
    ask              ask one question from the terminal, with the retrieval details
    evaluate         retrieval or answer evaluation (exit code 1 if below thresholds)
    check-tests      check the test set against the knowledge base (no LLM)
    check-offerings  check the offering inventory's quotations against the knowledge base
    baseline        accept an evaluation run as the baseline to compare against
    compare          compare an evaluation run with the baseline
    generate-tests   write evaluation questions from the knowledge base with an LLM
    import-golden    turn config/golden-questions.json into evaluation/tests.jsonl
    visualize        save the 3D vector plot as an HTML file
    stats            what is in the knowledge base

Every command runs inside ONE asyncio event loop (asyncio.run(main)), because the
LLM and Qdrant clients are bound to the loop that first used them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from shopsage.logging_setup import configure_logging
from shopsage.settings import PROJECT_ROOT, get_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="shopsage", description="Production RAG assistant for any website"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="Run the API server and admin UI")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument(
        "--reload", action="store_true", help="Restart on code changes (development)"
    )

    commands.add_parser("ui", help="Run only the admin dashboard (no public API)")

    ingest = commands.add_parser("ingest", help="Crawl, chunk, embed and store")
    ingest.add_argument("--source", help="Only this content source id")
    ingest.add_argument("--force", action="store_true", help="Re-process unchanged pages too")
    ingest.add_argument(
        "--no-prune", action="store_true", help="Never delete pages missing from this crawl"
    )
    ingest.add_argument(
        "--recreate", action="store_true", help="Delete the collection and start from scratch"
    )
    ingest.add_argument(
        "--no-snapshot", action="store_true", help="Do not save the crawled pages to disk"
    )

    crawl = commands.add_parser("crawl", help="Crawl and save a snapshot (no LLM, no Qdrant)")
    crawl.add_argument("--source", help="Only this content source id")

    index = commands.add_parser("index", help="Build the knowledge base from a saved snapshot")
    index.add_argument("--snapshot", default="latest", help="Snapshot id (default: latest)")
    index.add_argument("--source", help="Only this content source id")
    index.add_argument("--force", action="store_true", help="Re-process unchanged pages too")
    index.add_argument(
        "--no-prune", action="store_true", help="Never delete pages missing from the snapshot"
    )
    index.add_argument(
        "--recreate", action="store_true", help="Delete the collection and start from scratch"
    )

    commands.add_parser("snapshots", help="List the saved crawl snapshots")

    export = commands.add_parser("export", help="Write the stored chunks as markdown files")
    export.add_argument("--output", default=str(PROJECT_ROOT / "data" / "export"))

    preview = commands.add_parser("preview", help="Dry-run a crawl (embeds and stores nothing)")
    preview.add_argument("--source", help="Content source id (default: the first)")
    preview.add_argument("--limit", type=int, default=5)

    ask = commands.add_parser("ask", help="Ask one question")
    ask.add_argument("question")

    evaluate = commands.add_parser("evaluate", help="Evaluate retrieval or answers")
    evaluate.add_argument("kind", choices=["retrieval", "answers"])
    evaluate.add_argument(
        "--tests",
        default=str(PROJECT_ROOT / "evaluation" / "tests.jsonl"),
        help="Path to a tests .jsonl file, or 'golden'",
    )
    evaluate.add_argument("--limit", type=int, default=0, help="Only the first N tests")
    evaluate.add_argument(
        "--test", type=int, default=None, help="Run one test (row number) verbosely"
    )
    evaluate.add_argument("--concurrency", type=int, default=4)
    evaluate.add_argument("--label", default="")
    evaluate.add_argument(
        "--min-pass-rate", type=float, default=None, help="Retrieval: fail below this %%"
    )
    evaluate.add_argument(
        "--min-accuracy", type=float, default=None, help="Answers: fail below this score"
    )
    evaluate.add_argument(
        "--no-compare", action="store_true", help="Do not compare with the baseline afterwards"
    )

    check = commands.add_parser("check-tests", help="Check the test set against the knowledge base")
    check.add_argument("--tests", default=str(PROJECT_ROOT / "evaluation" / "tests.jsonl"))

    commands.add_parser(
        "check-offerings", help="Check the offering inventory against the knowledge base"
    )

    baseline = commands.add_parser("baseline", help="Accept a run as the evaluation baseline")
    baseline.add_argument("kind", choices=["retrieval", "answers"])
    baseline.add_argument("--run", default=None, help="Run file (default: the newest run)")

    compare = commands.add_parser("compare", help="Compare an evaluation run with the baseline")
    compare.add_argument("kind", choices=["retrieval", "answers"])
    compare.add_argument("--run", default=None, help="Run file (default: the newest run)")
    compare.add_argument("--against", default=None, help="Run file (default: the baseline)")

    generate = commands.add_parser("generate-tests", help="Generate test questions with an LLM")
    generate.add_argument("--count", type=int, default=40)
    generate.add_argument("--output", default=str(PROJECT_ROOT / "evaluation" / "tests.jsonl"))
    generate.add_argument(
        "--with-golden", action="store_true", help="Also include the golden questions"
    )
    generate.add_argument("--force", action="store_true", help="Overwrite an existing file")

    import_golden = commands.add_parser(
        "import-golden", help="Write evaluation/tests.jsonl from config/golden-questions.json"
    )
    import_golden.add_argument("--output", default=str(PROJECT_ROOT / "evaluation" / "tests.jsonl"))
    import_golden.add_argument("--force", action="store_true", help="Overwrite an existing file")

    visualize = commands.add_parser("visualize", help="Save the vector store plot as HTML")
    visualize.add_argument("--question", default=None)
    visualize.add_argument("--method", choices=["tsne", "pca"], default="tsne")
    visualize.add_argument("--dims", type=int, choices=[2, 3], default=3)
    visualize.add_argument("--output", default=str(PROJECT_ROOT / "data" / "vectors.html"))

    commands.add_parser("stats", help="Summarise the knowledge base")

    args = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    if args.command == "serve":
        _serve(args)
    elif args.command == "ui":
        _ui()
    else:
        sys.exit(asyncio.run(_run_async(args)))


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "shopsage.api.main:app",
        host=args.host or settings.host,
        port=args.port or settings.port,
        reload=args.reload,
        log_level="warning",  # our own middleware logs every request
    )


def _ui() -> None:
    from shopsage.services import get_services
    from shopsage.ui.dashboard import DASHBOARD_CSS, THEME, build_dashboard

    build_dashboard(get_services()).launch(inbrowser=True, theme=THEME, css=DASHBOARD_CSS)


async def _run_async(args: argparse.Namespace) -> int:
    from shopsage.services import close_services

    try:
        handler = {
            "ingest": _ingest,
            "crawl": _crawl,
            "index": _index,
            "snapshots": _snapshots,
            "export": _export,
            "preview": _preview,
            "ask": _ask,
            "evaluate": _evaluate,
            "check-tests": _check_tests,
            "check-offerings": _check_offerings,
            "baseline": _baseline,
            "compare": _compare,
            "generate-tests": _generate,
            "import-golden": _import_golden,
            "visualize": _visualize,
            "stats": _stats,
        }[args.command]
        return await handler(args) or 0
    finally:
        await close_services()


# --- Commands ----------------------------------------------------------------------------


async def _ingest(args) -> int:
    from shopsage.ingestion.pipeline import IngestionPipeline
    from shopsage.ingestion.snapshots import SnapshotWriter
    from shopsage.services import get_services

    _require_llm()
    services = get_services()
    settings = services.settings
    pipeline = IngestionPipeline(services.profile, settings, services.store)
    snapshot = (
        None
        if args.no_snapshot
        else SnapshotWriter.start(
            settings.snapshot_path, services.profile.identity.site_id, settings.snapshot_keep
        )
    )
    report = await pipeline.run(
        source_id=args.source,
        force=args.force,
        prune=not args.no_prune,
        recreate=args.recreate,
        snapshot=snapshot,
    )
    print(json.dumps(report.as_dict(), indent=2))
    return 1 if any(source.failures for source in report.sources) else 0


async def _crawl(args) -> int:
    from shopsage.ingestion.snapshots import SnapshotWriter, crawl_to_snapshot
    from shopsage.scraper import build_crawlers
    from shopsage.site_profile import get_site_profile

    # Deliberately no get_services(): crawling needs neither the LLM nor Qdrant, so
    # it does not take the embedded-Qdrant lock and can run while `serve` is up.
    settings, profile = get_settings(), get_site_profile()
    writer = SnapshotWriter.start(
        settings.snapshot_path, profile.identity.site_id, settings.snapshot_keep
    )
    snapshot = await crawl_to_snapshot(build_crawlers(profile, args.source), writer)
    print(json.dumps(snapshot.manifest["sources"], indent=2))
    print(f"Saved snapshot {snapshot.id}: {snapshot.document_count} documents in {snapshot.folder}")
    print("Index it with:  uv run shopsage index")
    return 1 if snapshot.failed else 0


async def _index(args) -> int:
    from shopsage.ingestion.pipeline import IngestionPipeline
    from shopsage.ingestion.snapshots import load_snapshot
    from shopsage.services import get_services

    _require_llm()
    services = get_services()
    settings = services.settings
    snapshot = load_snapshot(
        settings.snapshot_path, services.profile.identity.site_id, args.snapshot
    )
    print(f"Indexing snapshot {snapshot.id} ({snapshot.document_count} documents)")
    pipeline = IngestionPipeline(services.profile, settings, services.store)
    report = await pipeline.run(
        force=args.force,
        prune=not args.no_prune,
        recreate=args.recreate,
        sources=snapshot.sources(args.source),
    )
    report.snapshot = snapshot.id
    print(json.dumps(report.as_dict(), indent=2))
    return 1 if any(source.failures for source in report.sources) else 0


async def _snapshots(args) -> int:
    from shopsage.ingestion.snapshots import list_snapshots
    from shopsage.site_profile import get_site_profile

    settings, site_id = get_settings(), get_site_profile().identity.site_id
    snapshots = list_snapshots(settings.snapshot_path, site_id)
    if not snapshots:
        print(f"No snapshots in {settings.snapshot_path / site_id}")
        return 0
    print(f"{'snapshot':<24} {'documents':>9} {'failed':>7}  sources")
    for snapshot in snapshots:
        sources = ", ".join(snapshot.manifest["sources"])
        print(f"{snapshot.id:<24} {snapshot.document_count:>9} {snapshot.failed:>7}  {sources}")
    print(f"\nFolder: {settings.snapshot_path / site_id}")
    return 0


async def _export(args) -> int:
    from shopsage.export import export_chunks
    from shopsage.services import get_services

    services = get_services()
    summary = await export_chunks(
        services.store, services.profile.identity.site_id, Path(args.output)
    )
    print(json.dumps(summary, indent=2))
    return 0


async def _preview(args) -> int:
    from shopsage.scraper import preview
    from shopsage.site_profile import get_site_profile

    profile = get_site_profile()
    sources = [s for s in profile.content.sources if args.source in (None, s.id)]
    if not sources:
        print(f"No content source '{args.source}'")
        return 1
    for document in await preview(sources[0], profile.identity.site_id, args.limit):
        print(
            f"\n=== [{document.content_type}] {document.title}\n{document.url or document.reference}"
        )
        print(f"{len(document.text):,} characters\n{document.text[:600]}...")
    return 0


async def _ask(args) -> int:
    from shopsage.rag.assistant import describe_plan
    from shopsage.services import get_services

    _require_llm()
    turn = await get_services().assistant.answer_question(args.question)
    print("\n" + turn.answer + "\n")
    if turn.retrieval:
        print(describe_plan(turn.retrieval.plan).replace("**", ""))
        print("\nContext used:")
        for number, chunk in enumerate(turn.used_chunks, start=1):
            print(f"  [{number}] rerank={chunk.rerank_score} {chunk.label}  {chunk.url or ''}")
        print("Timings (ms):", turn.retrieval.timings_ms)
    return 0


async def _evaluate(args) -> int:
    from shopsage.evaluation.evaluator import (
        evaluate_answer,
        evaluate_retrieval,
        run_concurrently,
        save_run,
        summarize_answers,
        summarize_retrieval,
    )
    from shopsage.evaluation.test_data import load_tests, tests_from_golden_questions
    from shopsage.services import get_services

    _require_llm()
    services = get_services()
    tests = (
        tests_from_golden_questions() if args.tests == "golden" else load_tests(Path(args.tests))
    )
    settings = services.profile.retrieval

    if args.test is not None:  # one test, printed in detail (like week-5's eval.py)
        test = tests[args.test]
        print(
            f"Question: {test.question}\nCategory: {test.category}\nKeywords: {test.keywords}\n"
            f"Expected URLs: {test.expected_urls}\nReference: {test.reference_answer}\n"
        )
        if args.kind == "retrieval":
            print(
                (await evaluate_retrieval(services.retriever, test, settings)).model_dump_json(
                    indent=2
                )
            )
        else:
            print(
                (await evaluate_answer(services.assistant, test, settings)).model_dump_json(
                    indent=2
                )
            )
        return 0

    tests = tests[: args.limit] if args.limit else tests
    # Retrieval traces (saved next to the run, see evaluation/trace_store.py).
    sink = [] if services.settings.retrieval_trace_enabled else None
    evaluate = (
        (lambda t: evaluate_retrieval(services.retriever, t, settings, trace_sink=sink))
        if args.kind == "retrieval"
        else (lambda t: evaluate_answer(services.assistant, t, settings, trace_sink=sink))
    )
    rows = []
    async for test, result, fraction in run_concurrently(tests, evaluate, args.concurrency):
        rows.append((test, result))
        print(f"\r{fraction:6.1%}  {len(rows)}/{len(tests)}", end="", flush=True)
    print()
    # Results arrive in completion order; save them in test-file order.
    position = {id(test): number for number, test in enumerate(tests)}
    rows.sort(key=lambda row: position[id(row[0])])

    summary = summarize_retrieval(rows) if args.kind == "retrieval" else summarize_answers(rows)
    corpus = {
        "collection": services.store.collection,
        "chunks": await services.store.count(services.profile.identity.site_id),
    }
    path = save_run(
        args.kind, summary, rows, settings, args.label, corpus=corpus, concurrency=args.concurrency
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved: {path}")
    from shopsage.evaluation.trace_store import save_traces

    if traces := save_traces(path, sink or []):
        print(f"Traces: {traces}")

    failed = [(t, r) for t, r in rows if not r.passed]
    if failed:
        print(f"\nFailed ({len(failed)}):")
        for test, result in failed:
            print(f"  [{test.category}] {test.question}  -> {result.reason}")

    if not args.no_compare:
        _print_comparison(args.kind, path)

    # Non-zero exit codes let a CI pipeline block a change that made things worse.
    if args.min_pass_rate is not None and summary.get("pass_rate", 0) < args.min_pass_rate:
        print(f"FAIL: pass rate below {args.min_pass_rate}%")
        return 1
    if args.min_accuracy is not None and (summary.get("accuracy") or 0) < args.min_accuracy:
        print(f"FAIL: accuracy below {args.min_accuracy}")
        return 1
    return 0


def _print_comparison(kind: str, run: Path) -> None:
    from shopsage.evaluation.compare import baseline_path, compare_with_baseline, format_comparison

    if not baseline_path(kind).exists():
        print(f"\nNo baseline yet. Accept this run as the baseline with: shopsage baseline {kind}")
        return
    print("\n" + format_comparison(compare_with_baseline(kind, run=run)))


async def _check_tests(args) -> int:
    from shopsage.evaluation.dataset_check import check_tests, load_chunks
    from shopsage.evaluation.test_data import load_tests
    from shopsage.services import get_services

    services = get_services()
    tests = load_tests(Path(args.tests))
    chunks = await load_chunks(services.store, services.profile.identity.site_id)
    report = check_tests(tests, chunks)
    categories = Counter(test.category for test in tests)
    print(f"{len(tests)} tests, checked against {report.chunks:,} stored chunks")
    print("Categories: " + ", ".join(f"{c} {n}" for c, n in sorted(categories.items())))
    for warning in report.warnings:
        print(f"  warning: {warning}")
    for error in report.errors:
        print(f"  ERROR:   {error}")
    print("OK" if report.ok else f"{len(report.errors)} error(s): fix the test set first")
    return 0 if report.ok else 1


async def _check_offerings(args) -> int:
    from shopsage.evaluation.dataset_check import load_chunks
    from shopsage.rag.offerings import check_offerings
    from shopsage.services import get_services

    services = get_services()
    profile = services.profile
    chunks = await load_chunks(services.store, profile.identity.site_id)
    checks = check_offerings(
        profile.content.offerings,
        chunks,
        profile.identity.site_id,
        [source.id for source in profile.content.sources],
    )
    print(f"{len(checks)} offerings, checked against {len(chunks):,} stored chunks")
    for check in checks:
        item = check.item
        where = check.defining.label if check.defining else "-"
        print(
            f"  {'ok ' if not check.problems else 'ERR'} {item.name} [{item.status}] defining: {where}"
        )
        for problem in check.problems:
            print(f"        {problem}")
    failed = sum(1 for check in checks if check.problems)
    print("OK" if not failed else f"{failed} offering(s) with problems: fix the inventory first")
    return 0 if not failed else 1


async def _baseline(args) -> int:
    from shopsage.evaluation.compare import load_run, set_baseline

    target = set_baseline(args.kind, Path(args.run) if args.run else None)
    print(f"Baseline for {args.kind} is now {target}")
    print(json.dumps(load_run(target)["summary"], indent=2))
    return 0


async def _compare(args) -> int:
    from shopsage.evaluation.compare import compare_with_baseline, format_comparison

    comparison = compare_with_baseline(
        args.kind,
        run=Path(args.run) if args.run else None,
        against=Path(args.against) if args.against else None,
    )
    print(format_comparison(comparison))
    return 0


async def _generate(args) -> int:
    from shopsage.evaluation.generate_tests import generate_tests
    from shopsage.evaluation.test_data import save_tests, tests_from_golden_questions
    from shopsage.services import get_services

    _require_llm()
    services = get_services()
    if Path(args.output).exists() and not args.force:
        print(f"{args.output} exists (it may be the curated test set). Use --output or --force.")
        return 1
    tests = await generate_tests(services.store, services.profile, count=args.count)
    if args.with_golden:
        tests += tests_from_golden_questions()
    save_tests(tests, Path(args.output))
    print(f"Wrote {len(tests)} tests to {args.output} - review them before trusting the scores!")
    return 0


async def _import_golden(args) -> int:
    from shopsage.evaluation.test_data import save_tests, tests_from_golden_questions

    output = Path(args.output)
    if output.exists() and not args.force:
        print(f"{output} exists (it may be the curated test set). Use --output or --force.")
        return 1
    tests = tests_from_golden_questions()
    save_tests(tests, output)
    print(f"Wrote {len(tests)} tests to {output}")
    return 0


async def _visualize(args) -> int:
    from shopsage.services import get_services
    from shopsage.visualize import vector_figure

    services = get_services()
    if args.question:
        _require_llm()
    figure = await vector_figure(
        services.store,
        services.profile.identity.site_id,
        dimensions=args.dims,
        method=args.method,
        question=args.question,
        retriever=services.retriever,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(args.output)
    print(f"Saved {args.output} - open it in a browser")
    return 0


async def _stats(args) -> int:
    from shopsage.services import get_services

    services = get_services()
    site_id = services.profile.identity.site_id
    types: Counter = Counter()
    documents: set[str] = set()
    async for point in services.store.scroll_points(
        services.store.site_filter(site_id), payload=["content_type", "document_id"]
    ):
        types[(point.payload or {}).get("content_type")] += 1
        documents.add((point.payload or {}).get("document_id"))
    print(f"Site: {site_id}   collection: {services.store.collection}")
    print(f"Documents: {len(documents):,}   chunks: {sum(types.values()):,}")
    for content_type, count in types.most_common():
        print(f"  {content_type:<12} {count:>6,} chunks")
    return 0


def _require_llm() -> None:
    missing = get_settings().missing_llm_settings()
    if missing:
        print(
            f"Missing required settings: {', '.join(missing)}. Copy .env.example to .env and fill them in."
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
