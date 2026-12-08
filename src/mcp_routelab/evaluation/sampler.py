"""Choose which catalog tools get an evaluation question, and which tools count as correct."""

import random
from collections import Counter, defaultdict
from collections.abc import Sequence

from pydantic import BaseModel

from mcp_routelab.models import ToolRecord
from mcp_routelab.retrieval.tokenize import tokenize

EquivalenceKey = tuple[str, str]


class EvalTarget(BaseModel):
    """A tool to write a question for, and every tool that counts as a correct answer."""

    tool: ToolRecord
    relevant_tool_ids: list[str]


def equivalence_key(tool: ToolRecord) -> EquivalenceKey:
    """Tools with the same normalised name and description are interchangeable."""
    return " ".join(tokenize(tool.name)), " ".join(tokenize(tool.description))


def group_equivalent(tools: Sequence[ToolRecord]) -> dict[EquivalenceKey, list[ToolRecord]]:
    groups: dict[EquivalenceKey, list[ToolRecord]] = defaultdict(list)
    for tool in tools:
        groups[equivalence_key(tool)].append(tool)
    return dict(groups)


def sample_targets(
    tools: Sequence[ToolRecord],
    n: int,
    per_server_cap: int = 3,
    min_description_chars: int = 30,
    seed: int = 0,
) -> list[EvalTarget]:
    """Pick up to n targets: one per equivalence group, at most per_server_cap per server."""
    if n < 1:
        raise ValueError("n must be at least 1")

    groups = group_equivalent(tools)
    candidates = sorted(
        (members[0] for members in groups.values()),
        key=lambda tool: tool.tool_id,
    )
    candidates = [t for t in candidates if len(t.description) >= min_description_chars]
    random.Random(seed).shuffle(candidates)

    chosen: list[ToolRecord] = []
    per_server: Counter[str] = Counter()
    for tool in candidates:
        if per_server[tool.server] >= per_server_cap:
            continue
        per_server[tool.server] += 1
        chosen.append(tool)
        if len(chosen) == n:
            break

    return [
        EvalTarget(
            tool=tool,
            relevant_tool_ids=sorted(m.tool_id for m in groups[equivalence_key(tool)]),
        )
        for tool in chosen
    ]
