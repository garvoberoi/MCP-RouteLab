"""Command-line interface for mcp-routelab."""

import argparse
import sys
from pathlib import Path

from mcp_routelab.catalog.loader import load_mcp_tools_dataset
from mcp_routelab.config import get_settings
from mcp_routelab.errors import RoutelabError
from mcp_routelab.evaluation.builder import build_queries
from mcp_routelab.evaluation.generation import GeminiQueryGenerator
from mcp_routelab.evaluation.sampler import sample_targets
from mcp_routelab.logging_conf import configure_logging


def _build_queries(args: argparse.Namespace) -> None:
    settings = get_settings()
    if settings.google_api_key is None:
        raise RoutelabError("Set GOOGLE_API_KEY (in .env or the environment) to generate queries")

    tools = load_mcp_tools_dataset(settings.catalog_path)
    targets = sample_targets(tools, n=args.n, per_server_cap=args.per_server_cap, seed=args.seed)
    generator = GeminiQueryGenerator(
        settings.google_api_key.get_secret_value(), settings.generator_model
    )
    summary = build_queries(targets, generator, args.out)
    print(summary)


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
