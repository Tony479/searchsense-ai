"""Keyword, semantic, hybrid and reranked search over one corpus."""

import time

import bm25s
import faiss
import numpy as np
import Stemmer
from sentence_transformers import CrossEncoder, SentenceTransformer

from searchsense.data import CACHE_DIR

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEPTH = 100  # how many results each first-stage method returns
METHODS = ("keyword", "semantic", "hybrid", "reranked")


def fuse(rankings, k=60, weights=None):
    """Reciprocal rank fusion: a document scores weight / (k + rank) in each list.

    Uses only positions, so BM25 and cosine scores never have to share a scale.
    """
    scores = {}
    for ranking, weight in zip(rankings, weights or [1] * len(rankings)):
        for rank, doc in enumerate(ranking, start=1):
            scores[int(doc)] = scores.get(int(doc), 0) + weight / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class SearchEngine:
    def __init__(self, corpus, rrf_k=60, semantic_weight=1.0, rerank_depth=20, blend=1.0):
        self.corpus, self.documents = corpus, corpus.documents
        self.rrf_k, self.semantic_weight = rrf_k, semantic_weight
        self.rerank_depth, self.blend = rerank_depth, blend
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25(k1=0.9, b=0.4)  # the settings BEIR's baseline uses
        self.bm25.index(self._tokens(self.documents), show_progress=False)
        self.embedder = SentenceTransformer(EMBEDDER, device="cpu")
        self.reranker = CrossEncoder(RERANKER, device="cpu", max_length=256)
        vectors = self._document_vectors()
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _tokens(self, texts):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def _document_vectors(self):
        path = CACHE_DIR / f"{self.corpus.name}.npy"
        if path.exists():
            vectors = np.load(path)
            if len(vectors) == len(self.documents):
                return vectors
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        vectors = self.embed(self.documents, progress=True)
        np.save(path, vectors)
        return vectors

    def embed(self, texts, progress=False):
        return self.embedder.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=progress, convert_to_numpy=True
        ).astype(np.float32)

    def keyword(self, query):
        depth = min(DEPTH, len(self.documents))
        found, scores = self.bm25.retrieve(self._tokens([query]), k=depth, show_progress=False)
        return found[0][scores[0] > 0].tolist()

    def semantic(self, query):
        found = self.index.search(self.embed([query]), min(DEPTH, len(self.documents)))[1]
        return found[0].tolist()

    def fuse(self, keyword, semantic):
        return fuse([keyword, semantic], self.rrf_k, [1, self.semantic_weight])[:DEPTH]

    def rerank_scores(self, query, docs):
        return self.reranker.predict([(query, self.documents[d]) for d in docs], show_progress_bar=False)

    def reorder(self, ranking, scores):
        """Reorder the top results by cross-encoder score.

        `blend` is how much the cross-encoder counts against the original order:
        1 trusts it completely, 0 ignores it. The rest of the list stays as it was.
        """
        top = ranking[: len(scores)]
        by_score = [top[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
        mixed = fuse([by_score, top], self.rrf_k, [self.blend, 1 - self.blend])
        return mixed + ranking[len(scores) :]

    def search(self, query, method="reranked"):
        """Return (ranked document positions, milliseconds spent in each stage)."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        timings = {}

        def timed(stage, function, *args):
            began = time.perf_counter()
            result = function(*args)
            timings[stage] = (time.perf_counter() - began) * 1000
            return result

        if method == "keyword":
            return timed("keyword", self.keyword, query), timings
        if method == "semantic":
            return timed("semantic", self.semantic, query), timings
        ranking = timed("fusion", self.fuse, timed("keyword", self.keyword, query), timed("semantic", self.semantic, query))
        if method == "reranked" and ranking:
            scores = timed("rerank", self.rerank_scores, query, ranking[: self.rerank_depth])
            ranking = self.reorder(ranking, scores)
        return ranking, timings
