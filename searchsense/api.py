"""SearchSense API and comparison page.

    uvicorn searchsense.api:app

Then open http://127.0.0.1:8000. Set SEARCHSENSE_DATASET=scifact for the science corpus.
"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse

from searchsense.data import load_corpus
from searchsense.engine import SearchEngine
from searchsense.evaluate import SETTINGS_FILE


@asynccontextmanager
async def lifespan(app):
    name = os.environ.get("SEARCHSENSE_DATASET", "fiqa")
    settings = json.loads(SETTINGS_FILE.read_text())[name]
    app.state.engine = SearchEngine(load_corpus(name), **settings)
    yield


app = FastAPI(title="SearchSense AI", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "page.html")


@app.get("/info")
def info(request: Request):
    corpus = request.app.state.engine.corpus
    return {"dataset": corpus.name, "documents": len(corpus.ids)}


@app.get("/search")
def search(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=500)],
    method: Literal["keyword", "semantic", "hybrid", "reranked"] = "reranked",
    k: Annotated[int, Query(ge=1, le=50)] = 10,
):
    engine = request.app.state.engine
    ranking, timings = engine.search(q, method)
    return {
        "query": q,
        "method": method,
        "milliseconds": {stage: round(value, 1) for stage, value in timings.items()},
        "results": [
            {"id": engine.corpus.ids[d], "title": engine.corpus.titles[d], "text": engine.corpus.texts[d][:400]}
            for d in ranking[:k]
        ],
    }
