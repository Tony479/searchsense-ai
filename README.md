# SearchSense AI

A search engine that combines keyword matching with meaning. It runs BM25 and a
transformer embedding search side by side, merges the two lists, and can rerank
the best results with a cross-encoder. There is an API and a page that shows any
two methods next to each other.

## Results

Two public datasets from the BEIR benchmark, using their official test queries
and human relevance judgements.

**FiQA:** 57,638 finance answers, 648 questions

| Method | MRR@10 | NDCG@10 | Recall@10 | Recall@100 | Median time per query |
|---|---|---|---|---|---|
| Keyword (BM25) | 0.299 | 0.238 | 0.300 | 0.538 | 0.7 ms |
| Semantic | 0.445 | 0.369 | 0.441 | 0.706 | 25 ms |
| Hybrid | 0.475 | 0.397 | 0.469 | 0.719 | 26 ms |
| Hybrid + reranking | **0.481** | **0.410** | **0.492** | 0.719 | 2,035 ms |

**SciFact:** 5,183 research abstracts, 300 scientific claims

| Method | MRR@10 | NDCG@10 | Recall@10 | Recall@100 | Median time per query |
|---|---|---|---|---|---|
| Keyword (BM25) | 0.641 | 0.676 | 0.801 | 0.913 | 0.5 ms |
| Semantic | 0.605 | 0.645 | 0.783 | 0.925 | 14 ms |
| Hybrid | **0.688** | **0.723** | **0.850** | 0.948 | 17 ms |
| Hybrid + reranking | 0.688 | 0.723 | 0.850 | 0.948 | 2,353 ms |

As a check on the evaluation code, my BM25 scores (0.238 and 0.676) are close to
the [published Pyserini ones](https://castorini.github.io/pyserini/2cr/beir.html)
(0.236 and 0.679).

What this shows:

- **Semantic search isn't always better.** On FiQA it beats BM25 by 0.130 NDCG@10
  (95% interval 0.105 to 0.155). On SciFact BM25 scores higher, though the
  difference could be chance (interval for semantic minus keyword: -0.069 to 0.006).
- **Combining them is better than either one** on both datasets. Hybrid adds
  0.028 over semantic search on FiQA and 0.078 on SciFact, for about 2 ms.
- **Reranking is hard to justify on a CPU.** It adds 0.014 on FiQA, adds nothing
  measurable on SciFact, and takes 2 seconds per query. Letting the cross-encoder
  decide the order alone made results worse in tuning; it only helped when mixed
  with the hybrid order.

### Where each method fails

Keyword search wins on rare, exact terms: gene names such as PPM1D, drug names
such as ivermectin, abbreviations such as EBITDA and CFD. The embedding model
blurs these into their general topic.

Semantic search wins when the answer uses other words. "Is it possible to see
option prices from the past?" is answered by a post about historical data
vendors, and "co-IR blockade" by an abstract on cancer immunotherapy.

Neither understands negation. SciFact has pairs like "does cause" and "does not
cause" adverse events, and both versions retrieve the same abstract. For finding
evidence that is fine, but the engine can't tell you which claim is true.

The test writes 16 such examples per dataset to `searchsense/results/test_results.json`.

## How it works

1. BM25 (`k1=0.9, b=0.4`) with stemming and stop words removed.
2. `all-MiniLM-L6-v2` embeds documents and queries. FAISS does exact search.
3. Reciprocal rank fusion merges the two lists using positions only, so the two
   kinds of score never have to share a scale.
4. `ms-marco-MiniLM-L6-v2` reads the query with each of the top 50 documents and
   its ranking is fused with the hybrid one.

Fusion and reranking settings were chosen on 300 separate tuning queries per
dataset. The test queries were used once.

## Limits

- Both models are small and used as published, without fine-tuning.
- The embedding model reads the first 256 tokens (about 200 words), so anything later in a
  long document is invisible to semantic search.
- Times are from a laptop CPU (i5-1235U), one query at a time.

## Run it

Needs Python 3.12. From this folder:

```
pip install -r requirements.txt
python -m searchsense.data              # downloads both datasets
python -m searchsense.evaluate tune     # first run embeds FiQA, 30 to 60 minutes on a CPU
python -m searchsense.evaluate test
uvicorn searchsense.api:app             # then open http://127.0.0.1:8000
python -m pytest
```

The API: `GET /search?q=...&method=hybrid&k=10`, with `method` one of `keyword`,
`semantic`, `hybrid` or `reranked`. Interactive docs are at `/docs`.

Data: [BEIR](https://github.com/beir-cellar/beir), with SciFact (Wadden et al.,
2020) and FiQA (Maia et al., 2018).

Built with help from Claude Code.
