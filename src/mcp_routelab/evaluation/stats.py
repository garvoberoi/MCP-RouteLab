"""Bootstrap confidence intervals and paired comparisons over per-question scores."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from mcp_routelab.evaluation.runner import RetrieverReport

Ranks = Sequence[int | None]


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def hit_scores(ranks: Ranks, k: int) -> list[float]:
    """1.0 for each question whose correct tool is in the top k, else 0.0."""
    return [1.0 if r is not None and r <= k else 0.0 for r in ranks]


def mrr_scores(ranks: Ranks) -> list[float]:
    """The reciprocal rank of each question's first correct tool, or 0.0 if missing."""
    return [1.0 / r if r is not None else 0.0 for r in ranks]


def bootstrap_interval(
    scores: Sequence[float], n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> Interval:
    """Mean of the scores with a percentile bootstrap interval."""
    if len(scores) == 0:
        raise ValueError("Cannot bootstrap zero scores")
    values = np.asarray(scores, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), size=(n_resamples, len(values)))
    means = values[picks].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Interval(float(values.mean()), float(low), float(high))


def paired_interval(
    scores_a: Sequence[float], scores_b: Sequence[float], **kwargs: float
) -> Interval:
    """Interval for the mean of (a minus b), matched question by question."""
    if len(scores_a) != len(scores_b):
        raise ValueError("Paired comparisons need the same questions in the same order")
    return bootstrap_interval(np.asarray(scores_a) - np.asarray(scores_b), **kwargs)


METRICS: dict[str, Callable[[Ranks], list[float]]] = {
    "hit@5": lambda ranks: hit_scores(ranks, 5),
    "MRR": mrr_scores,
}


def _plain(interval: Interval) -> str:
    return f"{interval.estimate:.3f} [{interval.low:.3f}, {interval.high:.3f}]"


def _signed(interval: Interval) -> str:
    verdict = "clear" if interval.excludes_zero else "unclear"
    return f"{interval.estimate:+.3f} [{interval.low:+.3f}, {interval.high:+.3f}] {verdict}"


def format_confidence_report(
    reports: Sequence[RetrieverReport], n_resamples: int = 2000, seed: int = 0
) -> str:
    """Text tables with a 95% interval per method, and paired differences between methods."""
    question_ids = sorted(reports[0].ranks)
    if any(sorted(report.ranks) != question_ids for report in reports):
        raise ValueError("All reports must cover the same questions")
    ranks = {r.name: [r.ranks[qid] for qid in question_ids] for r in reports}
    options = {"n_resamples": n_resamples, "seed": seed}
    metrics = list(METRICS)

    lines = [f"95% bootstrap intervals over {len(question_ids)} questions"]
    lines.append(f"{'method':<16}" + "".join(f"{m:<28}" for m in metrics))
    for name, values in ranks.items():
        cells = [_plain(bootstrap_interval(METRICS[m](values), **options)) for m in metrics]
        lines.append(f"{name:<16}" + "".join(f"{cell:<28}" for cell in cells))

    if len(reports) > 1:
        lines += ["", "Paired differences (A - B, per row label), same questions"]
        lines.append(f"{'pair':<16}" + "".join(f"{m:<40}" for m in metrics))
        for first, second in combinations(ranks, 2):
            cells = [
                _signed(
                    paired_interval(METRICS[m](ranks[second]), METRICS[m](ranks[first]), **options)
                )
                for m in metrics
            ]
            lines.append(f"{second + ' - ' + first:<16}" + "".join(f"{c:<40}" for c in cells))
        lines += ["", "'clear' means the interval excludes 0; 'unclear' means it could be luck."]
    return "\n".join(lines)
