from pathlib import Path

from mcp_routelab.cli import build_parser


def test_build_queries_defaults():
    args = build_parser().parse_args(["build-queries"])
    assert args.n == 300
    assert args.per_server_cap == 3
    assert args.out == Path("data/eval/queries.jsonl")


def test_build_queries_accepts_overrides():
    args = build_parser().parse_args(["build-queries", "--n", "6", "--out", "x.jsonl"])
    assert args.n == 6
    assert args.out == Path("x.jsonl")
