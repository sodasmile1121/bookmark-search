"""Search API and search page. Start with: uvicorn app.api:app --host 127.0.0.1 --port 8000

All configuration comes from environment variables: DATABASE_URL, SEARCH_RUN_ID (which embedding run to search),
SEARCH_MODE (vector, keyword or hybrid).
"""
import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, JSONResponse

from app import embedding
from app.adapters import threads
from app.db import connect
from app.indexing import IndexingBusy, index_new_posts
from app.ingest import insert_items
from app.answer import MODEL, MissingCredentialsError, generate_answer
from app.posts import get_posts
from app.hybrid import MODES, search_by_mode

RUN_ID = int(os.environ["SEARCH_RUN_ID"])
SEARCH_MODE = os.environ.get("SEARCH_MODE", "vector")  # vector | keyword | hybrid; stays "vector" until hybrid is validated
if SEARCH_MODE not in MODES:
    raise RuntimeError(f"SEARCH_MODE must be one of {MODES}, got {SEARCH_MODE!r}")
IMPORT_TOKEN = os.environ.get("IMPORT_TOKEN")  # shared secret for the write endpoints; if unset, all imports are rejected
SNIPPET_CHARS = 140


@asynccontextmanager
async def lifespan(_: FastAPI):
    embedding.embed(["warmup"])  # load the model at startup so the first query does not pay the loading cost
    yield


app = FastAPI(title="Bookmark Search", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "web" / "index.html")


@app.get("/api/search")
def api_search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(5, ge=1, le=20)):
    hits = search_by_mode(SEARCH_MODE, q.strip(), k, RUN_ID)
    posts = get_posts([c for c, _ in hits])
    results = []
    for code, score in hits:
        p = posts.get(code)
        if not p:
            continue
        text = " ".join(p["text"].split())
        results.append({
            "code": code,
            "score": round(score, 4),  # cosine, BM25 or RRF score depending on SEARCH_MODE
            "author": p["author"],
            "time": (p["time"] or "")[:10],
            "snippet": text[:SNIPPET_CHARS] + ("…" if len(text) > SNIPPET_CHARS else ""),
            "url": p["url"],
        })
    return {"query": q, "run_id": RUN_ID, "mode": SEARCH_MODE, "results": results}


class AnswerRequest(BaseModel):
    q: str = Field(min_length=1, max_length=200)
    codes: list[str] = Field(min_length=1, max_length=10)  # post codes from the matched-posts tab; their order is the citation number


@app.post("/api/answer")
def api_answer(req: AnswerRequest):
    """Summarize the retrieved posts. The front end sends the codes back so the summary uses exactly the posts shown on screen."""
    posts_by_code = get_posts(req.codes)
    posts = [posts_by_code[c] for c in req.codes if c in posts_by_code]
    try:
        answer = generate_answer(req.q.strip(), posts)
    except (MissingCredentialsError, anthropic.AuthenticationError):
        raise HTTPException(503, "Anthropic credentials are not set (set ANTHROPIC_API_KEY, or run `ant auth login`)")
    except anthropic.APIError as e:
        raise HTTPException(502, f"LLM call failed: {type(e).__name__}")
    return {"query": req.q, "model": MODEL, "answer": answer, "used": len(posts)}


def _check_token(token: str | None) -> None:
    """Imports write to the database, so they must be authenticated; otherwise any web page in the browser could post data to localhost."""
    if not IMPORT_TOKEN:
        raise HTTPException(503, "IMPORT_TOKEN is not set on the server; import is disabled")
    if not token or not hmac.compare_digest(token.encode(), IMPORT_TOKEN.encode()):
        raise HTTPException(401, "Invalid IMPORT_TOKEN")


class ImportRequest(BaseModel):
    items: list[dict] = Field(max_length=200)


@app.post("/api/import")
def api_import(req: ImportRequest, x_import_token: str | None = Header(None)):
    """Import a batch of Threads posts (idempotent). Returns the status of each item, in request order."""
    _check_token(x_import_token)
    with connect() as conn, conn.cursor() as cur:
        statuses = insert_items(cur, threads.to_row, req.items)
    return {"statuses": statuses, **{k: statuses.count(k) for k in ("new", "existing", "invalid")}}


@app.post("/api/index")
def api_index(x_import_token: str | None = Header(None)):
    """Embed posts that do not have vectors yet (only the new ones).

    Safe to call twice at once: the second call returns 409 right away instead of colliding with the first.
    The extension shows `detail` as its message."""
    _check_token(x_import_token)
    try:
        return {"run_id": RUN_ID, "indexed": index_new_posts(RUN_ID)}
    except IndexingBusy:
        return JSONResponse(status_code=409, content={"run_id": RUN_ID, "indexed": 0, "status": "busy",
                                                       "detail": "Indexing is already running; the new posts will be searchable when it finishes."})
