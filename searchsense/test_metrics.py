"""Expected values here were worked out by hand."""

import math

import pytest

from searchsense.metrics import evaluate, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

RANKED = ["a", "b", "c", "d", "e"]


def test_precision_and_recall():
    relevant = {"a", "c", "z"}  # two of the three are in the list
    assert precision_at_k(RANKED, relevant, 5) == pytest.approx(2 / 5)
    assert recall_at_k(RANKED, relevant, 5) == pytest.approx(2 / 3)
    assert precision_at_k(RANKED, relevant, 1) == 1


def test_precision_divides_by_k_for_short_lists():
    assert precision_at_k(["a"], {"a"}, 10) == pytest.approx(0.1)


def test_ndcg():
    assert ndcg_at_k(RANKED, {"a", "b"}, 5) == pytest.approx(1)
    assert ndcg_at_k(RANKED, {"c"}, 5) == pytest.approx(0.5)  # 1 / log2(4)
    # hits at positions 1 and 3, best possible is positions 1 and 2
    expected = (1 + 0.5) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"a", "c"}, 5) == pytest.approx(expected)
    assert ndcg_at_k(RANKED, {"z"}, 5) == 0


def test_ndcg_is_perfect_when_more_relevant_items_than_k():
    assert ndcg_at_k(["a", "b"], {"a", "b", "c"}, 2) == pytest.approx(1)


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {"d", "e"}) == pytest.approx(1 / 4)
    assert reciprocal_rank(RANKED, {"d"}, k=3) == 0


def test_evaluate_averages_over_users():
    result = evaluate([["a"], ["a"]], [{"a"}, {"b"}], ks=(1,))
    assert result == {"precision@1": 0.5, "recall@1": 0.5, "ndcg@1": 0.5}


def test_evaluate_refuses_users_without_relevant_items():
    with pytest.raises(ValueError):
        evaluate([["a"]], [set()])
