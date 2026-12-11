import pytest

from mcp_routelab.evaluation.metrics import first_relevant_rank, summarize
from mcp_routelab.models import SearchHit


def hits(*tool_ids):
    return [SearchHit(tool_id=t, score=1.0, rank=i) for i, t in enumerate(tool_ids, start=1)]


def test_finds_the_rank_of_the_correct_tool():
    assert first_relevant_rank(hits("a", "b", "c"), ["c"]) == 3


def test_returns_none_when_the_correct_tool_is_missing():
    assert first_relevant_rank(hits("a", "b"), ["z"]) is None
    assert first_relevant_rank([], ["z"]) is None


def test_any_tool_in_the_answer_key_counts_and_the_best_rank_wins():
    assert first_relevant_rank(hits("x", "twin2", "twin1"), ["twin1", "twin2"]) == 2


def test_summary_of_a_small_example():
    result = summarize([1, 3, None, 12], ks=(1, 3, 5, 10))
    assert result.n == 4
    assert result.hit_at == {1: 0.25, 3: 0.5, 5: 0.5, 10: 0.5}
    assert result.mrr == pytest.approx((1 + 1 / 3 + 0 + 1 / 12) / 4)


def test_perfect_retrieval_scores_one():
    result = summarize([1, 1, 1])
    assert result.mrr == 1.0
    assert all(value == 1.0 for value in result.hit_at.values())


def test_no_hits_scores_zero():
    result = summarize([None, None])
    assert result.mrr == 0.0
    assert all(value == 0.0 for value in result.hit_at.values())


def test_summarising_nothing_is_an_error():
    with pytest.raises(ValueError):
        summarize([])
