"""Ranking metrics used by all three projects.

Every function takes one user's (or query's) ranked list, best first, and the
set of items that were actually relevant. Average over users with `evaluate`.
"""

import math

import numpy as np


def precision_at_k(ranked, relevant, k):
    """Share of the top k that is relevant. Short lists are still divided by k."""
    return sum(item in relevant for item in ranked[:k]) / k


def recall_at_k(ranked, relevant, k):
    """Share of the relevant items that appear in the top k."""
    return sum(item in relevant for item in ranked[:k]) / len(relevant)


def ndcg_at_k(ranked, relevant, k):
    """Like recall, but a hit counts for more the higher it is ranked."""
    dcg = sum(1 / math.log2(rank + 2) for rank, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return dcg / ideal


def reciprocal_rank(ranked, relevant, k=None):
    """1 / position of the first relevant item, or 0 if there isn't one."""
    for rank, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1 / rank
    return 0.0


def evaluate(ranked_lists, relevant_sets, ks=(10, 20)):
    """Average metrics over users. Users with nothing relevant are refused."""
    if len(ranked_lists) != len(relevant_sets):
        raise ValueError("need one ranked list per relevant set")
    if not all(relevant_sets):
        raise ValueError("every user needs at least one relevant item")
    results = {}
    for name, metric in [("precision", precision_at_k), ("recall", recall_at_k), ("ndcg", ndcg_at_k)]:
        for k in ks:
            values = [metric(r, s, k) for r, s in zip(ranked_lists, relevant_sets)]
            results[f"{name}@{k}"] = float(np.mean(values))
    return results
