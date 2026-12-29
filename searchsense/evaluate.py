"""Measure every search method.

    python -m searchsense.evaluate tune    # choose settings on the tuning queries
    python -m searchsense.evaluate test    # final tables, run once settings are fixed
"""

import argparse
import itertools
import json

import numpy as np

from searchsense.data import RESULTS_DIR, TUNING_SPLIT, load_corpus, load_queries
from searchsense.engine import METHODS, SearchEngine
from searchsense.metrics import evaluate, ndcg_at_k, reciprocal_rank

SETTINGS_FILE = RESULTS_DIR / "settings.json"
TUNING_QUERIES = 300
DEEPEST = 50


def measure(rankings, relevant):
    scores = evaluate(rankings, relevant, ks=(10, 100))
    return {
        "MRR@10": float(np.mean([reciprocal_rank(r, s, 10) for r, s in zip(rankings, relevant)])),
        "NDCG@10": scores["ndcg@10"],
        "Recall@10": scores["recall@10"],
        "Recall@100": scores["recall@100"],
    }


def show(results):
    columns = list(next(iter(results.values())))
    print("| Method | " + " | ".join(columns) + " |\n|" + "---|" * (len(columns) + 1))
    for name, values in results.items():
        print(f"| {name} | " + " | ".join(f"{values[c]:.3f}" for c in columns) + " |")


def tune_one(name):
    corpus = load_corpus(name)
    queries, relevant = load_queries(corpus, TUNING_SPLIT[name])
    if len(queries) > TUNING_QUERIES:
        picked = np.random.default_rng(0).choice(len(queries), TUNING_QUERIES, replace=False)
        queries, relevant = [queries[i] for i in picked], [relevant[i] for i in picked]
    engine = SearchEngine(corpus)
    keyword = [engine.keyword(q) for q in queries]
    semantic = [engine.semantic(q) for q in queries]
    print(name, "tuning queries:", len(queries))
    show({"keyword": measure(keyword, relevant), "semantic": measure(semantic, relevant)})

    best = -1
    for k, weight in itertools.product([10, 60], [0.5, 1, 2, 4]):
        engine.rrf_k, engine.semantic_weight = k, weight
        rankings = [engine.fuse(a, b) for a, b in zip(keyword, semantic)]
        score = measure(rankings, relevant)["NDCG@10"]
        print(f"  fusion k={k} semantic weight={weight}: NDCG@10 {score:.4f}", flush=True)
        if score > best:
            best, hybrid = score, rankings
            settings = {"rrf_k": k, "semantic_weight": weight}
    engine.rrf_k = settings["rrf_k"]

    scores = [engine.rerank_scores(q, r[:DEEPEST]) for q, r in zip(queries, hybrid)]
    best = -1
    for depth, blend in itertools.product([10, 20, 50], [0.3, 0.5, 0.7, 1.0]):
        engine.blend = blend
        rankings = [engine.reorder(r, s[:depth]) for r, s in zip(hybrid, scores)]
        score = measure(rankings, relevant)["NDCG@10"]
        print(f"  rerank depth={depth} blend={blend}: NDCG@10 {score:.4f}", flush=True)
        if score > best:
            best = score
            settings.update(rerank_depth=depth, blend=blend)
    print(name, "chosen:", settings, flush=True)
    return settings


def tune():
    RESULTS_DIR.mkdir(exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({name: tune_one(name) for name in TUNING_SPLIT}, indent=2))


def interval(a, b, relevant, rounds=5000):
    """NDCG@10 gain of a over b with a 95% interval, resampling queries."""
    gain = np.array([ndcg_at_k(x, r, 10) - ndcg_at_k(y, r, 10) for x, y, r in zip(a, b, relevant)])
    rng = np.random.default_rng(0)
    means = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(rounds)]
    return [float(gain.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]


def failures(corpus, queries, relevant, keyword, semantic, n=8):
    """Queries where one first-stage method does much better than the other."""
    gap = np.array([ndcg_at_k(s, r, 10) - ndcg_at_k(k, r, 10) for k, s, r in zip(keyword, semantic, relevant)])

    def describe(i):
        answer = next(iter(relevant[i]))
        return {"query": queries[i], "gap": float(gap[i]), "a relevant document": corpus.documents[answer][:300]}

    order = np.argsort(gap, kind="stable")
    return {
        "share where semantic is better": float((gap > 0).mean()),
        "share where keyword is better": float((gap < 0).mean()),
        "keyword wins": [describe(i) for i in order[:n]],
        "semantic wins": [describe(i) for i in order[::-1][:n]],
    }


def test():
    settings, output = json.loads(SETTINGS_FILE.read_text()), {}
    for name in TUNING_SPLIT:
        corpus = load_corpus(name)
        queries, relevant = load_queries(corpus, "test")
        engine = SearchEngine(corpus, **settings[name])
        for method in METHODS:
            engine.search(queries[0], method)  # warm up before timing
        rankings, timings = {}, {}
        for method in METHODS:
            found = [engine.search(q, method) for q in queries]
            rankings[method] = [r for r, _ in found]
            totals = [sum(t.values()) for _, t in found]
            timings[method] = {"median ms": float(np.median(totals)), "95th percentile ms": float(np.percentile(totals, 95))}
            print(name, method, "done", flush=True)
        results = {method: measure(r, relevant) for method, r in rankings.items()}
        output[name] = {
            "documents": len(corpus.ids), "queries": len(queries), "settings": settings[name],
            "results": results, "time per query": timings,
            "NDCG@10 gains with 95% interval": {
                "semantic over keyword": interval(rankings["semantic"], rankings["keyword"], relevant),
                "hybrid over semantic": interval(rankings["hybrid"], rankings["semantic"], relevant),
                "reranked over hybrid": interval(rankings["reranked"], rankings["hybrid"], relevant),
                "reranked over keyword": interval(rankings["reranked"], rankings["keyword"], relevant),
            },
            "failures": failures(corpus, queries, relevant, rankings["keyword"], rankings["semantic"]),
        }
        show(results)
        print(json.dumps({k: output[name][k] for k in ("time per query", "NDCG@10 gains with 95% interval")}, indent=2))
    (RESULTS_DIR / "test_results.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "test"])
    {"tune": tune, "test": test}[parser.parse_args().stage]()
