"""Rough token accounting: what listing tools in an assistant's context would cost."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

from mcp_routelab.models import ToolRecord

CHARS_PER_TOKEN = 4
DEFAULT_KS = (1, 3, 5, 10)


def render_tool(tool: ToolRecord) -> str:
    """The text an assistant would be shown for one tool: name, description, parameters."""
    payload: dict[str, object] = {"name": tool.name, "description": tool.description}
    if tool.parameters:
        payload["parameters"] = tool.parameters
    return json.dumps(payload, ensure_ascii=False)


def estimate_tokens(text: str) -> int:
    """Rough estimate at about 4 characters per token. Reliable for ratios, not exact counts."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


@dataclass(frozen=True)
class TokenReport:
    n_tools: int
    total_tokens: int
    mean_tokens_per_tool: float
    shortlist_tokens: dict[int, float]

    def saved_fraction(self, k: int) -> float:
        return 1 - self.shortlist_tokens[k] / self.total_tokens


def token_report(tools: Sequence[ToolRecord], ks: Sequence[int] = DEFAULT_KS) -> TokenReport:
    if not tools:
        raise ValueError("Cannot measure an empty catalog")
    total = sum(estimate_tokens(render_tool(tool)) for tool in tools)
    mean = total / len(tools)
    return TokenReport(
        n_tools=len(tools),
        total_tokens=total,
        mean_tokens_per_tool=mean,
        shortlist_tokens={k: k * mean for k in ks},
    )


def format_token_report(report: TokenReport) -> str:
    lines = [
        f"Catalog: {report.n_tools} tools, about {report.total_tokens:,} tokens "
        f"({report.mean_tokens_per_tool:.0f} per tool)",
        "",
        f"{'shortlist':<11}{'tokens':>10}{'saved':>9}",
    ]
    for k in sorted(report.shortlist_tokens):
        lines.append(
            f"top {k:<7}{report.shortlist_tokens[k]:>10,.0f}{report.saved_fraction(k):>9.1%}"
        )
    lines += [
        "",
        "Estimates use ~4 characters per token. Shortlist cost is k times the average tool size.",
        "The gateway's two fixed tool definitions add a small constant, measured once it exists.",
    ]
    return "\n".join(lines)
