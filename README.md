# Bookmark Search

Semantic search over my saved Threads posts. Describe a post vaguely ("the one about AI writing code and not
understanding it") and get the original post back, with its URL.

Threads has no search over saved posts, and what I remember is never a keyword. So the posts are synced into a local
Postgres database, embedded, and searched by meaning. The same search is exposed four ways: a web page, a summary with
citations, an MCP server for Claude Desktop, and an agent loop I wrote myself.

It is a single-user project that runs on localhost (329 posts as of December 2026), built to learn retrieval, MCP and
agents, and to measure them honestly. The evaluation results, including the ones where an idea did not help, are below.

## Demo

The same question asked two ways: 「我存過哪些有關大廠（FAANG）的貼文嗎？」 ("Which posts did I save about big tech
companies?"). Account names and links are blurred.

**Web page (fixed retrieval).** The summary says it found no posts about the FAANG companies and suggests trying company
names. The five matching posts have nothing to do with big tech.

![Web search demo](docs/demo/web.gif)

**Agent.** It first searched "FAANG 大廠" and found nothing useful, then rewrote the query with company names
("Google Meta Amazon 科技公司 工程師 面試 offer") and cited five posts, four of them about jobs or culture at Amazon, Google or
Meta. Its last line says so: the word FAANG found nothing, the company names did.

![Agent demo](docs/demo/agent.gif)

Full-quality videos: [web](docs/demo/web.mp4), [agent](docs/demo/agent.mp4). This is one recorded run and a second run
cites slightly different posts; the [evaluation](#evaluation) below uses three runs per query. The posts are other people's
and are written in Chinese.

## Architecture

Sync and indexing:

```mermaid
flowchart LR
  EXT["Chrome extension<br/>(runs only when I click Sync)"] -->|new posts, with a secret token| IMP["/api/import"]
  IMP --> DB[("Postgres + pgvector<br/>raw_posts, chunks, embeddings")]
  IMP --> IDX["indexing<br/>embed only the new posts (bge-m3)"]
  IDX --> DB
```

Search, and everything that uses it:

```mermaid
flowchart LR
  UI["Web UI"] --> API["FastAPI"]
  API -->|top 5 posts + question| LLM["Claude API<br/>summary with [n] citations"]
  DESK["Claude Desktop + Skill"] -->|MCP, stdio| MCP["MCP server<br/>search_saved_posts (read-only)"]
  AGENT["agent.py<br/>my own tool loop"] -->|MCP, stdio| MCP
  AGENT <-->|tool calls| LLM2["Claude API"]
  API --> SEARCH["vector search<br/>(BM25 and hybrid also available)"]
  MCP --> SEARCH
  SEARCH --> DB[("Postgres + pgvector")]
```

### Design decisions

| Decision | Why |
|---|---|
| **Raw-first.** The original post is stored as-is (`payload JSONB`) and never changed; chunks and vectors are derived tables | Retrieval needs experiments (other models, other chunking). Derived data can be rebuilt without scraping again |
| Dedup key is `(source, external_id)`, the post code, not the URL | The URL contains the author's handle, which can change. Re-importing is idempotent |
| One chunk per post | Posts are short (median about 113 characters) |
| Embeddings belong to an `embedding_runs` row (model, chunking, parameters) | A query vector must come from the same model as the document vectors. A new model means a new run, not an overwrite |
| `BAAI/bge-m3` locally, cosine distance, **no ANN index** | Free, good Chinese support, and brute force over a few hundred rows is instant |
| Vector search is the default | Hybrid retrieval was tried and did not beat it on held-out queries (see below) |
| The MCP tool is read-only and takes only `query`; `k` is fixed at 5 | When the model could choose `k`, the same question returned 5 posts in one run and 8 in another, which changed the answer |
| Post text is cleaned in one place (`app/sanitize.py`) before it goes into any prompt | A stranger's post containing `</post>` could close our block early and pass for instructions. The web summary and the MCP tool used to handle this differently |
| Indexing is one job at a time (a PostgreSQL advisory lock); a second `/api/index` call gets a 409 "already running" | Two jobs adding the same vectors collided on the primary key and the second one rolled back its whole batch |
| Sync happens in the user's own browser, on a button click | The project never asks for Threads or Meta credentials and never logs in from a server |

## Evaluation

Queries are short, written by me the way I actually search, and each has a labeled set of correct posts. Metrics are
precision@5 and recall@5. A single-answer query can score at most 0.2 precision, so the ceilings are shown too.

**Hold-out set: 30 queries, frozen with a SHA-256 checksum before any run. Each mode was run once, with no tuning afterwards.**

| Mode | Precision@5 | Recall@5 |
|---|---|---|
| vector (default) | 0.413 | 0.724 |
| hybrid (BM25 + rank fusion) | 0.400 | 0.724 |
| keyword (BM25 only) | 0.160 | 0.318 |
| ceiling | 0.607 | 0.900 |

- Hybrid was better on 1 query, worse on 3 and the same on 26. **It did not beat plain vector search, so vector stays the default.**
- On the 59-query development set, hybrid had looked slightly better (semantic recall 0.640 to 0.654). That gain did not
  reproduce on the hold-out, which is the reason the hold-out exists.
- Keyword-only search loses on 22 of 30 queries: people search by meaning, not by the words in the post.

Hybrid here means BM25 over character bigrams with a term-coverage gate, fused with the vector ranking by reciprocal
rank fusion (k=60). The labeled queries contain other people's posts, so they are not published; the harness is in
[eval/run_eval.py](eval/run_eval.py) and refuses to run a frozen set whose checksum no longer matches.

### Speed

Measured on an Apple M1 laptop with 16 GB of memory, CPU only, 329 posts, embedding model already loaded:

- **Search** (one web request: the search, then fetching the posts it found): **p50 137 ms, p95 140 ms** over 88 distinct
  queries, 3 rounds each. About 120 ms is embedding the query; the database part (brute-force cosine distance, no ANN
  index) is about 18 ms.
- **Connections matter more than the scan.** The first version opened a new database connection for every query and took
  p50 185 ms, p95 190 ms. A new connection plus a trivial query costs about 10 ms, a connection from the pool 1.7 ms, and the
  scan over a few hundred vectors is cheap, so most of what looked like "database time" was connection setup. The code now
  uses a connection pool and checks the embedding model of a run once per process instead of on every query.
- **Indexing:** about 9 posts per second. A sync that brings a few new posts is embedded in about a second, and
  re-embedding all 329 posts takes about 37 seconds.
- Not measured: calls to the Claude API (summary, agent).

### Claude Skill

[skills/saved-post-search](skills/saved-post-search/SKILL.md) tells Claude Desktop when to use the search tool and how to
answer from it: only from what the posts say, with the URL of each claim, and an honest "not found" when nothing matches.

I compared Claude Desktop with and without the skill on 10 questions, one run each, by hand. Treat this as an
observation, not a benchmark:

- It loaded on every question about saved posts and not on a translation request.
- Without the skill, 4 of 9 answers added content that was not in the posts (outside knowledge, or personal context from
  Claude's memory). With the skill, one answer added a short tip of its own.
- With the skill, answers to "list everything about X" questions tended to include slightly fewer posts.

### Agent

[app/agent.py](app/agent.py) is a tool-use loop written by hand on the Claude API. It starts the MCP server, lets the model
search as many times as it needs (rephrasing when results look wrong), and returns the answer together with a trace:
every model call, every tool call, token counts, and every URL the tool returned, so citations can be checked against it.

It handles `end_turn`, `tool_use` (several calls per turn, tools that fail), `max_tokens`, `refusal`, and a turn limit
that forces a final answer. The system prompt tells it not to search for clearly unrelated messages and not to answer
from its own knowledge when the collection has nothing. 19 unit tests cover the loop with a fake model and a fake MCP
session, so they run without network or cost.

#### Agent evaluation

10 retrieval queries and 6 behaviour queries, written before the first run and frozen with a SHA-256 checksum (the agent code and
prompt were not touched afterwards). The control is the fixed retrieval the web page uses: the vector top 5, with no agent.
Each retrieval query ran 3 times; the agent's cited posts are scored against the labeled answers.
Run it with `python -m eval.run_agent_eval --yes` (it prints a cost estimate and stops unless you pass `--yes`).

| Recall (found / all labeled answers) | Fixed retrieval, top 5 | Agent |
|---|---|---|
| all 10 queries | 0.53 | **0.72** |
| list queries (3) | 0.10 | **0.63** |
| one query with two topics | 0.40 | 0.60 |
| general queries (3) | 0.54 | 0.57 |
| single-answer queries whose words differ from the post (3) | 1.00 | 1.00 |

- **Where it helps:** the list queries. Written the way a person asks ("which posts did I save about FAANG companies?") the
  plain vector search found nothing in its top 5 for two of them; the agent rewrote them into keywords, searched 2 to 3 times and
  found 4 of 7 and 3 of 3. Part of that gain is the agent turning a chatty question into search terms.
- **Where it does not:** queries with many answers (13 or 7 labeled) where both stop at 3 or 4, and single-answer queries where
  the vector search already finds the post in its top 5 (nothing left to gain).
- **Precision is not comparable at top 5**: the fixed retrieval always shows 5 posts and the agent shows what it judged
  relevant (1 to 8). Given the same number of posts as the agent showed, the vector search scores precision 0.27 against the
  agent's 0.77, because for three single-answer queries the right post was in the top 5 but not first, and the agent picked it.
- **Behaviour:** 6 of 6. It did not search for the three unrelated requests (weather, a translation, "write me an app"), and for
  the three topics that are not saved it said so; where it mentioned a near-miss post it said why that post was not what was
  asked (checked by reading the answers).
- **Cost and reliability:** 36 runs cost $1.57 (about $0.04 and 15 seconds each, 1 to 3 searches). Every run ended normally,
  and all 30 retrieval runs cited only URLs the search had actually returned.
- **Limits:** one set of 10 queries. The labels were made by reading the whole collection, so they are not blind, and the
  candidates came partly from vector search, which if anything favours the baseline. The 3 runs per query were almost
  identical (one query varied), so repeating them added little. A single-answer query can score at most 0.2 precision at top 5.

## Run it

Requirements: Docker, Python 3.11, and (optional) Claude credentials for summaries and the agent.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt   # exact versions; see the note at the top of the file

cp .env.example .env              # then set POSTGRES_PASSWORD, DATABASE_URL and IMPORT_TOKEN
docker compose up -d --wait       # Postgres + pgvector
set -a; . ./.env; set +a          # load the settings (once per terminal)
python -m app.migrate             # create or update the tables (safe to run again; see "Database changes")

python -m app.ingest saved.json   # import posts (see "Getting posts in")
python -m app.indexing            # embed new posts; the first run downloads bge-m3 (a couple of GB)
uvicorn app.api:app --host 127.0.0.1 --port 8000     # http://127.0.0.1:8000
```

The web page has two tabs: the matching posts, and a summary of them with `[n]` citations that jump to the post.
The summary and the agent call the Claude API. Credentials are picked up from the environment: run `ant auth login`, or
set `ANTHROPIC_API_KEY`.

### Getting posts in

The Chrome extension in [extension/](extension/) adds a sync button to the Threads saved page.
Load it unpacked from `chrome://extensions`, open its options page, paste the `IMPORT_TOKEN` from `.env`, then open the
saved page and click **Sync saved posts**. It scrolls through the page and sends only posts the database does not have: it
stops after 5 consecutive posts that already exist (a re-saved old post jumps to the top, so it does not stop at the
first duplicate), and then the new posts are embedded. Nothing runs unless you click.

### MCP server and skill

Add this to Claude Desktop's `claude_desktop_config.json`, with real paths and your database URL, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "saved-posts": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "app.mcp_server"],
      "cwd": "/absolute/path/to/this/repo",
      "env": {
        "DATABASE_URL": "postgresql://rag:<password>@localhost:5432/rag",
        "SEARCH_RUN_ID": "2"
      }
    }
  }
}
```

To add the skill, zip the folder (`cd skills && zip -r saved-post-search.zip saved-post-search`) and upload it as a skill in Claude Desktop's settings.

### Agent

```bash
python -m app.agent "the post where someone said AI writes my code and I stop understanding it"
```

It prints the answer, then one line per model call (stop reason, tool calls, tokens) and whether every cited URL was
actually returned by the search.

### Tests

```bash
python -m unittest discover tests            # all Python tests
cd extension && npm install && npm test      # extension logic; npm install adds jsdom, the only dependency
```

- The Python tests that need PostgreSQL (migrations, the importer, the indexing lock) create a throwaway database
  `rag_test_<random>` on the server in `DATABASE_URL` (or `TEST_DATABASE_URL`) and drop it afterwards; your own database is
  never written to. With no server reachable they are skipped, not failed.
- Without jsdom the 3 extension tests that read a page's DOM are skipped (5 of 8 run). `npm test` works on Node 20 and 22. On
  Node 21 or newer you can also run `node --test "extension/tests/*.test.js"` from the repo root; the quoted form does not
  work on Node 20, and the old `node --test extension/tests` fails on Node 22.
- GitHub Actions runs both on every push and pull request ([.github/workflows/ci.yml](.github/workflows/ci.yml)): the Python
  tests against a pgvector PostgreSQL service, and the extension tests on Node 20 and 22. CI installs
  `requirements-test.txt`, which leaves out torch and sentence-transformers because no test loads the model.

### Database changes

The tables are defined by the numbered SQL files in [migrations/](migrations/). `python -m app.migrate` applies the ones the
database has not seen yet, in order and in one transaction, and records them in `schema_migrations`;
`python -m app.migrate --status` shows what is applied and what is pending. To change the schema, add a new file
(`0002_add_something.sql`); a file that was already applied is never edited, and the runner refuses if one was. A database
created before migrations existed is adopted as it is: the first file only uses `IF NOT EXISTS`, so running it there changes
nothing and just records it.

### Settings

| Variable | Meaning |
|---|---|
| `DATABASE_URL`, `POSTGRES_*` | Database connection and the container's credentials |
| `DB_POOL_MAX` | Most database connections a process keeps open (default 4) |
| `SEARCH_RUN_ID` | Which embedding run search uses (`python -m app.indexing --rebuild` creates a new run) |
| `SEARCH_MODE` | `vector` (default), `keyword` or `hybrid` |
| `IMPORT_TOKEN` | Secret the extension sends with imports. Without it, imports are rejected |
| `LLM_MODEL`, `LLM_EFFORT` | Model and effort for summaries and the agent (default `claude-opus-5-5`, `medium`) |
| `EMBEDDING_MODEL` | Embedding model (default `BAAI/bge-m3`) |
| `HF_HUB_OFFLINE=1` | Optional: skip the network check for the cached embedding model on startup |

## Layout

```
app/
  api.py          FastAPI: search, summary, import, indexing, and the web page
  db.py           pooled database connections
  migrate.py      apply migrations/*.sql in order
  sanitize.py     one place that cleans other people's text before it goes into a prompt
  embedding.py    text to vector (bge-m3), nothing else
  posts.py        fetch post text, author, date and URL by post code
  search.py       vector search
  bm25.py         BM25 scoring over character bigrams (no database needed)
  keyword.py      keeps a BM25 index of a run in memory and refreshes it
  fusion.py       reciprocal rank fusion
  hybrid.py       search by mode: vector, keyword or hybrid
  indexing.py     embed new posts (daily) or build a new run (--rebuild)
  ingest.py       idempotent import into raw_posts
  answer.py       summary with citations from the top posts
  mcp_server.py   read-only MCP tool: search_saved_posts
  agent.py        hand-written agent loop over the MCP tool
  adapters/       source-specific parsing (Threads today; a new source is a new adapter)
extension/        Chrome extension (Manifest V3) for incremental sync
skills/           Claude Skill for Claude Desktop
eval/             evaluation harness
tests/            unit tests
migrations/       numbered SQL files: raw and derived tables
.github/          CI workflow
requirements.txt  pinned versions (requirements-test.txt: the subset CI installs)
```

## Limitations

- Un-saving a post is not detected, so the database keeps posts you removed from your saved list.
- Only text is indexed. A post that is mostly an image is hard to find, and link-card titles, other carousel pages and
  threads are not part of the index.
- The first version of an edited post is the one that is kept.
- The extension depends on Threads' page structure and will break when it changes.
- Search by meaning is weak on proper nouns, English fragments and inference ("an engineer in Hsinchu").
- Summaries and agent answers can still be wrong. Open the cited post to check.
- The web page and the extension are in English, but summaries and agent answers come back in Traditional Chinese, like the
  posts and the queries, and so do the prompts behind them.
- Built for one user on one machine: no login, and the API only listens on `127.0.0.1`.
- Saved posts are other people's content. They stay in your own database; only the text a summary or the agent needs is
  sent to the Claude API.
