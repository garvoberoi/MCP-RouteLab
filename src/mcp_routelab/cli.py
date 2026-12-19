"""Command-line interface for mcp-routelab."""

import argparse
import sys
from pathlib import Path

from mcp_routelab.catalog.loader import load_mcp_tools_dataset
from mcp_routelab.config import get_settings
from mcp_routelab.errors import RoutelabError
from mcp_routelab.evaluation.builder import build_queries
from mcp_routelab.evaluation.dataset import read_queries, write_queries
from mcp_routelab.evaluation.gemini_client import GeminiJsonClient
from mcp_routelab.evaluation.generation import LlmQueryGenerator
from mcp_routelab.evaluation.judging import LlmQueryJudge
from mcp_routelab.evaluation.judgments import (
    compare_with_sheet,
    filter_queries,
    read_judgments,
    run_judging,
)
from mcp_routelab.evaluation.misses import format_miss, load_ranks, sample_missed
from mcp_routelab.evaluation.plotting import plot_scaling
from mcp_routelab.evaluation.review import (
    read_review_sheet,
    summarize_review,
    write_review_sheet,
)
from mcp_routelab.evaluation.runner import (
    evaluate_retriever,
    format_report,
    validate_queries,
    write_report,
)
from mcp_routelab.evaluation.sampler import sample_targets
from mcp_routelab.evaluation.scaling import (
    DEFAULT_SIZES,
    format_scaling,
    run_scaling,
    write_scaling,
)
from mcp_routelab.evaluation.stats import format_confidence_report
from mcp_routelab.evaluation.tokens import format_token_report, token_report
from mcp_routelab.gateway.config_file import load_upstream_specs
from mcp_routelab.gateway.server import create_server
from mcp_routelab.gateway.stdio import open_gateway
from mcp_routelab.logging_conf import configure_logging
from mcp_routelab.retrieval.factory import AVAILABLE, build_retrievers


def _build_queries(args: argparse.Namespace) -> None:
    settings = get_settings()
    if settings.google_api_key is None:
        raise RoutelabError("Set GOOGLE_API_KEY (in .env or the environment) to generate queries")

    tools = load_mcp_tools_dataset(settings.catalog_path)
    targets = sample_targets(tools, n=args.n, per_server_cap=args.per_server_cap, seed=args.seed)
    client = GeminiJsonClient(settings.google_api_key.get_secret_value(), settings.generator_model)
    summary = build_queries(targets, LlmQueryGenerator(client), args.out)
    print(summary)


def _serve(args: argparse.Namespace) -> None:
    # No print() here: on stdio, stdout carries the protocol. Logs go to stderr.
    settings = get_settings()
    specs = load_upstream_specs(args.config or settings.upstreams_file)

    def retriever_factory(tools):
        return build_retrievers([settings.retriever], tools, settings)[0]

    def opener():
        return open_gateway(specs, retriever_factory, settings.default_top_k)

    create_server(opener).run()


def _misses(args: argparse.Namespace) -> None:
    settings = get_settings()
    tool_list = load_mcp_tools_dataset(settings.catalog_path)
    tools = {tool.tool_id: tool for tool in tool_list}
    ranks_by_method = load_ranks(args.results)
    sample = sample_missed(
        read_queries(args.queries), ranks_by_method, args.method, args.k, args.n, args.seed
    )
    retriever = build_retrievers([args.method], tool_list, settings)[0]

    print(
        f"{args.method} missed {sample.total_missed} of {sample.total_questions} questions at "
        f"hit@{args.k}; {sample.missed_by_all} of those were missed by every method."
    )
    print(f"Showing {len(sample.sampled)} at random (seed {args.seed}).\n")
    for position, query in enumerate(sample.sampled, start=1):
        hits = retriever.search(query.query, 3)
        print(
            format_miss(
                position, len(sample.sampled), query, tools, hits, ranks_by_method, args.method
            )
        )
        print()


def _review_sheet(args: argparse.Namespace) -> None:
    settings = get_settings()
    tools = {tool.tool_id: tool for tool in load_mcp_tools_dataset(settings.catalog_path)}
    count = write_review_sheet(
        read_queries(args.queries), tools, args.out, n=args.n, seed=args.seed
    )
    print(f"Wrote {count} rows to {args.out}. Fill the 'verdict' column with y, n or unsure.")


def _review_summary(args: argparse.Namespace) -> None:
    print(summarize_review(read_review_sheet(args.sheet)))


def _judge_queries(args: argparse.Namespace) -> None:
    settings = get_settings()
    if settings.google_api_key is None:
        raise RoutelabError("Set GOOGLE_API_KEY (in .env or the environment) to run the judge")

    tools = {tool.tool_id: tool for tool in load_mcp_tools_dataset(settings.catalog_path)}
    model = settings.judge_model or settings.generator_model
    client = GeminiJsonClient(settings.google_api_key.get_secret_value(), model)
    print(run_judging(read_queries(args.queries), tools, LlmQueryJudge(client), args.out))


def _compare_judge(args: argparse.Namespace) -> None:
    judgments = read_judgments(args.judgments)
    queries = {query.query_id: query for query in read_queries(args.queries)}
    agreement = compare_with_sheet(judgments, read_review_sheet(args.sheet))

    print(f"compared={agreement.compared} agreed={agreement.agreed} ({agreement.rate:.0%})")
    for (sheet_verdict, judge_verdict), count in sorted(agreement.confusion.items()):
        print(f"  sheet={sheet_verdict:<7} judge={judge_verdict:<7} {count}")
    for query_id, sheet_verdict, judge_verdict in agreement.disagreements:
        query = queries[query_id]
        print(f"\n{query_id}: sheet={sheet_verdict} judge={judge_verdict}")
        print(f"  request: {query.query}")
        print(f"  target:  {query.relevant_tool_ids[0]}")
        print(f"  judge:   {judgments[query_id].reason}")


def _filter_queries(args: argparse.Namespace) -> None:
    drop = {part.strip() for part in args.drop.split(",") if part.strip()}
    queries = read_queries(args.queries)
    kept = filter_queries(queries, read_judgments(args.judgments), drop)
    write_queries(args.out, kept)
    print(
        f"kept {len(kept)} of {len(queries)} queries (dropped: {', '.join(sorted(drop))}) -> {args.out}"
    )


def _evaluate(args: argparse.Namespace) -> None:
    settings = get_settings()
    tools = load_mcp_tools_dataset(settings.catalog_path)
    queries = read_queries(args.queries)
    validate_queries(queries, {tool.tool_id: tool for tool in tools})

    reports = [
        evaluate_retriever(retriever, queries, args.depth)
        for retriever in build_retrievers(args.retrievers, tools, settings)
    ]
    print(format_report(reports))
    print()
    print(format_confidence_report(reports))
    if args.out:
        metadata = {
            "queries_file": str(args.queries),
            "n_queries": len(queries),
            "catalog_size": len(tools),
            "depth": args.depth,
            "embedding_model": settings.embedding_model,
        }
        write_report(args.out, reports, metadata)
        print(f"\nSaved results to {args.out}")


def _token_savings(args: argparse.Namespace) -> None:
    tools = load_mcp_tools_dataset(get_settings().catalog_path)
    print(format_token_report(token_report(tools)))


def _scale(args: argparse.Namespace) -> None:
    settings = get_settings()
    tools = load_mcp_tools_dataset(settings.catalog_path)
    queries = read_queries(args.queries)
    validate_queries(queries, {tool.tool_id: tool for tool in tools})

    points = run_scaling(
        tools,
        queries,
        args.sizes,
        lambda subset: build_retrievers(args.retrievers, subset, settings),
        depth=args.depth,
        seed=args.seed,
    )
    print(format_scaling(points))
    if args.out:
        metadata = {
            "queries_file": str(args.queries),
            "n_queries": len(queries),
            "seed": args.seed,
            "embedding_model": settings.embedding_model,
        }
        write_scaling(args.out, points, metadata)
        print(f"\nSaved results to {args.out}")


def _plot_scaling(args: argparse.Namespace) -> None:
    plot_scaling(args.results, args.out)
    print(f"Saved chart to {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="routelab", description="Tools for the mcp-routelab gateway and evaluation lab."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-queries", help="generate evaluation questions with Gemini")
    build.add_argument("--n", type=int, default=300, help="number of tools to write questions for")
    build.add_argument("--per-server-cap", type=int, default=3)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--out", type=Path, default=Path("data/eval/queries.jsonl"))
    build.set_defaults(handler=_build_queries)

    sheet = commands.add_parser(
        "review-sheet", help="write a CSV of sample queries to label by hand"
    )
    sheet.add_argument("--queries", type=Path, default=Path("data/eval/queries.jsonl"))
    sheet.add_argument("--n", type=int, default=40)
    sheet.add_argument("--seed", type=int, default=0)
    sheet.add_argument("--out", type=Path, default=Path("data/eval/review_sheet.csv"))
    sheet.set_defaults(handler=_review_sheet)

    summary = commands.add_parser("review-summary", help="summarise a hand-labelled review sheet")
    summary.add_argument("--sheet", type=Path, default=Path("data/eval/review_sheet.csv"))
    summary.set_defaults(handler=_review_summary)

    judge = commands.add_parser(
        "judge-queries", help="have an LLM judge check each question's answer"
    )
    judge.add_argument("--queries", type=Path, default=Path("data/eval/queries.jsonl"))
    judge.add_argument("--out", type=Path, default=Path("data/eval/judgments.jsonl"))
    judge.set_defaults(handler=_judge_queries)

    compare = commands.add_parser(
        "compare-judge", help="compare the judge with the hand-labelled sheet"
    )
    compare.add_argument("--judgments", type=Path, default=Path("data/eval/judgments.jsonl"))
    compare.add_argument("--sheet", type=Path, default=Path("data/eval/review_sheet.csv"))
    compare.add_argument("--queries", type=Path, default=Path("data/eval/queries.jsonl"))
    compare.set_defaults(handler=_compare_judge)

    keep = commands.add_parser(
        "filter-queries", help="write a cleaned query file using the judge's verdicts"
    )
    keep.add_argument("--queries", type=Path, default=Path("data/eval/queries.jsonl"))
    keep.add_argument("--judgments", type=Path, default=Path("data/eval/judgments.jsonl"))
    keep.add_argument("--drop", default="n", help="comma-separated verdicts to remove: n, unsure")
    keep.add_argument("--out", type=Path, default=Path("data/eval/queries_clean.jsonl"))
    keep.set_defaults(handler=_filter_queries)

    evaluate = commands.add_parser("evaluate", help="score retrieval strategies on a query set")
    evaluate.add_argument("--queries", type=Path, default=Path("data/eval/queries_clean.jsonl"))
    evaluate.add_argument("--retrievers", nargs="+", choices=AVAILABLE, default=list(AVAILABLE))
    evaluate.add_argument("--depth", type=int, default=20)
    evaluate.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    evaluate.set_defaults(handler=_evaluate)

    savings = commands.add_parser("token-savings", help="estimate the context saved by a shortlist")
    savings.set_defaults(handler=_token_savings)

    scale = commands.add_parser("scale", help="measure quality as the catalog grows")
    scale.add_argument("--queries", type=Path, default=Path("data/eval/queries_clean.jsonl"))
    scale.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES))
    scale.add_argument("--retrievers", nargs="+", choices=AVAILABLE, default=list(AVAILABLE))
    scale.add_argument("--depth", type=int, default=20)
    scale.add_argument("--seed", type=int, default=0)
    scale.add_argument("--out", type=Path, default=Path("results/scaling.json"))
    scale.set_defaults(handler=_scale)

    plot = commands.add_parser("plot-scaling", help="draw the scaling chart from saved results")
    plot.add_argument("--results", type=Path, default=Path("results/scaling.json"))
    plot.add_argument("--out", type=Path, default=Path("docs/scaling.png"))
    plot.set_defaults(handler=_plot_scaling)

    misses = commands.add_parser(
        "misses", help="show a random sample of the questions a method misses"
    )
    misses.add_argument("--method", choices=AVAILABLE, default="dense")
    misses.add_argument("--k", type=int, default=5)
    misses.add_argument("--n", type=int, default=10)
    misses.add_argument("--seed", type=int, default=0)
    misses.add_argument("--queries", type=Path, default=Path("data/eval/queries_clean.jsonl"))
    misses.add_argument("--results", type=Path, default=Path("results/benchmark.json"))
    misses.set_defaults(handler=_misses)

    serve = commands.add_parser("serve", help="run the gateway as an MCP server over stdio")
    serve.add_argument("--config", type=Path, default=None, help="upstream servers file")
    serve.set_defaults(handler=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(get_settings())
    try:
        args.handler(args)
    except RoutelabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
