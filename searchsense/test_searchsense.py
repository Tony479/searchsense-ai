"""Fast checks with small fake models, so no downloads are needed."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from searchsense import engine as engine_module
from searchsense.api import app
from searchsense.data import Corpus
from searchsense.engine import SearchEngine, fuse

WORDS = ["loan", "stock", "tax", "cat"]
TEXTS = ["a loan is borrowed money", "buy a stock", "income tax rules", "my cat sleeps", "loan and tax"]


class FakeEmbedder:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, **kwargs):
        vectors = np.array([[t.lower().count(w) + 0.01 for w in WORDS] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class FakeReranker:
    def __init__(self, *args, **kwargs):
        pass

    def predict(self, pairs, **kwargs):
        return np.array([-len(text) for _, text in pairs], dtype=float)  # prefers short documents


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_module, "SentenceTransformer", FakeEmbedder)
    monkeypatch.setattr(engine_module, "CrossEncoder", FakeReranker)
    monkeypatch.setattr(engine_module, "CACHE_DIR", tmp_path)
    return SearchEngine(Corpus("tiny", list("abcde"), [""] * 5, TEXTS), rerank_depth=2)


def test_fusion_matches_hand_calculation():
    # with k=1: docs 1 and 2 each score 1/2 + 1/3, doc 3 only 1/4
    assert fuse([[1, 2], [2, 1, 3]], k=1)[2] == 3
    assert fuse([[1, 2], [2, 1]], k=1, weights=[1, 3])[0] == 2


def test_keyword_search_finds_exact_words_only(engine):
    assert set(engine.keyword("loan")) == {0, 4}
    assert engine.keyword("zebra") == []


def test_semantic_search_ranks_the_closest_first(engine):
    assert engine.semantic("cat")[0] == 3


def test_reranking_keeps_the_same_documents(engine):
    hybrid, _ = engine.search("loan tax", "hybrid")
    reranked, timings = engine.search("loan tax", "reranked")
    assert sorted(hybrid) == sorted(reranked)
    assert hybrid[2:] == reranked[2:]  # only the top 2 were reranked
    assert set(timings) == {"keyword", "semantic", "fusion", "rerank"}


def test_blend_zero_leaves_the_order_alone(engine):
    engine.blend = 0
    assert engine.reorder([3, 1, 2], [0.1, 0.5, 0.9]) == [3, 1, 2]
    engine.blend = 1
    assert engine.reorder([3, 1, 2], [0.1, 0.5, 0.9]) == [2, 1, 3]


def test_unknown_method_is_refused(engine):
    with pytest.raises(ValueError):
        engine.search("loan", "magic")


def test_api(engine):
    app.state.engine = engine
    client = TestClient(app)  # used without "with", so startup doesn't load the real models
    body = client.get("/search", params={"q": "loan", "method": "keyword", "k": 1}).json()
    assert len(body["results"]) == 1 and "loan" in body["results"][0]["text"]
    assert client.get("/search", params={"q": ""}).status_code == 422
    assert client.get("/search", params={"q": "loan", "method": "magic"}).status_code == 422
