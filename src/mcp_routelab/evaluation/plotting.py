"""Charts for the README, drawn from saved experiment results."""

import json
from pathlib import Path

from mcp_routelab.errors import DatasetError, MissingDependencyError

PANELS = {
    "hit@5": lambda summary: summary["hit_at"]["5"],
    "MRR": lambda summary: summary["mrr"],
}


def load_scaling(path: Path) -> dict[int, dict[str, dict]]:
    """Read saved scaling results as {catalog size: {method: summary}}, sorted by size."""
    if not path.is_file():
        raise DatasetError(f"Scaling results not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))["results"]
    return {int(size): raw[size] for size in sorted(raw, key=int)}


def plot_scaling(results_path: Path, out_path: Path) -> None:
    """Draw hit@5 and MRR against catalog size, one line per method, and save a PNG."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingDependencyError(
            'Charts need the optional extra: pip install "mcp-routelab[plots]"'
        ) from exc

    data = load_scaling(results_path)
    sizes = list(data)
    methods = list(data[sizes[0]])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, (title, value) in zip(axes, PANELS.items(), strict=True):
        for method in methods:
            axis.plot(
                sizes, [value(data[size][method]) for size in sizes], marker="o", label=method
            )
        axis.set_ylim(0, 1)
        axis.set_xlabel("tools in the catalog")
        axis.set_ylabel(title)
        axis.set_title(title)
        axis.grid(alpha=0.3)
    axes[0].legend()

    questions = data[sizes[-1]][methods[0]]["n"]
    fig.suptitle(f"Retrieval quality as the catalog grows ({questions} questions)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
