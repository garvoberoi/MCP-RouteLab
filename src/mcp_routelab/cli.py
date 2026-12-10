"""Command-line interface for mcp-routelab."""

import argparse
import sys
from pathlib import Path

from mcp_routelab.catalog.loader import load_mcp_tools_dataset
from mcp_routelab.config import get_settings
from mcp_routelab.errors import RoutelabError
from mcp_routelab.evaluation.builder import build_queries
from mcp_routelab.evaluation.dataset import read_queries
from mcp_routelab.evaluation.gemini_client import GeminiJsonClient
from mcp_routelab.evaluation.generation import LlmQueryGenerator
from mcp_routelab.evaluation.review import (
    read_review_sheet,
    summarize_review,
    write_review_sheet,
)
from mcp_routelab.evaluation.sampler import sample_targets
from mcp_routelab.logging_conf import configure_logging


def _build_queries(args: argparse.Namespace) -> None:
    settings = get_settings()
    if settings.google_api_key is None:
        raise RoutelabError("Set GOOGLE_API_KEY (in .env or the environment) to generate queries")

    tools = load_mcp_tools_dataset(settings.catalog_path)
    targets = sample_targets(tools, n=args.n, per_server_cap=args.per_server_cap, seed=args.seed)
    client = GeminiJsonClient(settings.google_api_key.get_secret_value(), settings.generator_model)
    summary = build_queries(targets, LlmQueryGenerator(client), args.out)
    print(summary)


def _review_sheet(args: argparse.Namespace) -> None:
    settings = get_settings()
    tools = {tool.tool_id: tool for tool in load_mcp_tools_dataset(settings.catalog_path)}
    count = write_review_sheet(
        read_queries(args.queries), tools, args.out, n=args.n, seed=args.seed
    )
    print(f"Wrote {count} rows to {args.out}. Fill the 'verdict' column with y, n or unsure.")


def _review_summary(args: argparse.Namespace) -> None:
    print(summarize_review(read_review_sheet(args.sheet)))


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
