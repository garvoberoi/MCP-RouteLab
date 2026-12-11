import pytest

from mcp_routelab.evaluation.metrics import summarize
from mcp_routelab.evaluation.runner import RetrieverReport
from mcp_routelab.evaluation.stats import (
    bootstrap_interval,
    format_confidence_report,
    hit_scores,
    mrr_scores,
    paired_interval,
)


def make_report(name, ranks):
    return RetrieverReport(
        name=name,
        overall=summarize(ranks),
        by_style={},
        ranks={f"q{i}": r for i, r in enumerate(ranks)},
        ms_per_query=0.0,
    )


def test_per_question_scores():
    assert hit_scores([1, 6, None], 5) == [1.0, 0.0, 0.0]
    assert mrr_scores([1, 4, None]) == [1.0, 0.25, 0.0]


def test_interval_contains_the_estimate_and_is_reproducible():
    scores = [1.0, 0.0] * 30
    first = bootstrap_interval(scores, seed=1)
    assert first == bootstrap_interval(scores, seed=1)
    assert first.low <= first.estimate <= first.high
    assert first.estimate == pytest.approx(0.5)


def test_constant_scores_give_a_zero_width_interval():
    interval = bootstrap_interval([1.0] * 20)
    assert (interval.low, interval.high) == (1.0, 1.0)


def test_more_data_gives_a_narrower_interval():
    small = bootstrap_interval([1.0, 0.0] * 10)
    large = bootstrap_interval([1.0, 0.0] * 200)
    assert (large.high - large.low) < (small.high - small.low)


def test_a_consistent_gap_is_clear():
    assert paired_interval([1.0] * 50, [0.0] * 50).excludes_zero


def test_identical_scores_are_not_a_clear_difference():
    assert not paired_interval([1.0, 0.0] * 25, [1.0, 0.0] * 25).excludes_zero


def test_a_noisy_swap_is_unclear():
    assert not paired_interval([1.0, 0.0] * 25, [0.0, 1.0] * 25).excludes_zero


def test_pairs_must_line_up():
    with pytest.raises(ValueError):
        paired_interval([1.0], [1.0, 0.0])


def test_empty_scores_are_rejected():
    with pytest.raises(ValueError):
        bootstrap_interval([])


def test_report_lists_methods_pairs_and_verdicts():
    good = make_report("good", [1] * 40)
    bad = make_report("bad", [None] * 40)
    text = format_confidence_report([bad, good])
    assert "bad" in text and "good" in text
    assert "good - bad" in text
    assert "clear" in text
    assert "hit@5" in text and "MRR" in text


def test_report_rejects_mismatched_questions():
    one = make_report("one", [1, 2])
    other = make_report("other", [1, 2, 3])
    with pytest.raises(ValueError):
        format_confidence_report([one, other])
