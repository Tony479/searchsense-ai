"""Load BEIR datasets: documents, queries and human relevance judgements.

    python -m searchsense.data    # downloads SciFact and FiQA, about 20 MB
"""

import csv
import io
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

WORK_DIR = Path(os.environ.get("ML_WORK_DIR", Path.home() / "ml-work"))
DATA_DIR = WORK_DIR / "data" / "beir"
CACHE_DIR = WORK_DIR / "cache" / "searchsense"
RESULTS_DIR = Path(__file__).parent / "results"
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"

# The split used for choosing settings. SciFact has no "dev" file.
TUNING_SPLIT = {"scifact": "train", "fiqa": "dev"}


@dataclass
class Corpus:
    name: str
    ids: list
    titles: list
    texts: list

    @property
    def documents(self):
        return [f"{title} {text}".strip() for title, text in zip(self.titles, self.texts)]


def read_lines(name, member):
    with zipfile.ZipFile(DATA_DIR / f"{name}.zip") as archive:
        with archive.open(f"{name}/{member}") as file:
            yield from io.TextIOWrapper(file, encoding="utf-8", newline="")


def load_corpus(name):
    rows = [json.loads(line) for line in read_lines(name, "corpus.jsonl")]
    return Corpus(name, [r["_id"] for r in rows], [r.get("title", "") for r in rows], [r["text"] for r in rows])


def load_queries(corpus, split):
    """Return query texts and, for each, the set of relevant document positions."""
    position = {doc: i for i, doc in enumerate(corpus.ids)}
    texts = {row["_id"]: row["text"] for row in map(json.loads, read_lines(corpus.name, "queries.jsonl"))}
    relevant = {}
    for row in csv.DictReader(read_lines(corpus.name, f"qrels/{split}.tsv"), delimiter="\t"):
        if int(row["score"]) > 0:
            relevant.setdefault(row["query-id"], set()).add(position[row["corpus-id"]])
    return [texts[q] for q in relevant], list(relevant.values())


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in TUNING_SPLIT:
        target = DATA_DIR / f"{dataset}.zip"
        if not target.exists():
            urllib.request.urlretrieve(URL.format(dataset), target)
        corpus = load_corpus(dataset)
        for part in (TUNING_SPLIT[dataset], "test"):
            print(dataset, len(corpus.ids), "documents,", len(load_queries(corpus, part)[0]), part, "queries")
