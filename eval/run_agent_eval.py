"""Evaluate the agent (app/agent.py) on the frozen set eval/agent_eval.json, next to the fixed-RAG baseline.

Usage:
  python -m eval.run_agent_eval --baseline-only            # fixed RAG only: free, no model calls
  python -m eval.run_agent_eval                            # prints the plan and the cost estimate, then stops
  python -m eval.run_agent_eval --yes [--runs 3] [--only a001,b002]   # runs the agent (this spends API credit)

Two kinds of query:
  retrieval (a...)  the agent's cited posts are scored against the labeled answers, and compared with the fixed-RAG
                    baseline: the vector top 5, which is what the web page shows. The agent may cite any number of posts,
                    so precision is cited-and-correct / cited, and recall is cited-and-correct / all labeled answers.
  behavior  (b...)  no labeled answer. "unrelated" passes when the agent does not search and cites nothing; "not saved"
                    passes automatically when it cites nothing, and is flagged for a manual read otherwise.
Every run's answer and trace is saved to eval/agent_results_<time>.json (git-ignored: it quotes other people's posts).
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from app.agent import cited_urls, run_agent
from app.hybrid import search_by_mode

K = 5
PRICE_IN, PRICE_OUT = 4.0 / 1e6, 20.0 / 1e6   # USD per token for claude-opus-5-5; update if LLM_MODEL changes
EST_COST_PER_RUN = 0.08                       # a deliberately high guess, only used for the plan printed before spending
FROZEN = Path(__file__).parent / "agent_eval.json"


def load_frozen(path: Path = FROZEN) -> dict:
    raw = path.read_bytes()
    checksum = path.with_name(path.name + ".sha256")
    if checksum.exists() and hashlib.sha256(raw).hexdigest() != checksum.read_text().split()[0]:
        raise SystemExit(f"{path.name} does not match {checksum.name}: the labels changed after freezing")
    return json.loads(raw.decode("utf-8"))


def code_from_url(url: str) -> str | None:
    m = re.search(r"/post/([A-Za-z0-9_-]+)", url)
    return m.group(1) if m else None


def score(cited_codes: set[str], relevant: set[str], n_cited: int) -> tuple[float, float]:
    """Precision is over everything the answer cited (an invented URL counts as wrong); recall is over the labeled answers."""
    hit = len(cited_codes & relevant)
    return (hit / n_cited if n_cited else 0.0), hit / len(relevant)


def baseline_row(q: dict, run_id: int) -> dict:
    got = [c for c, _ in search_by_mode("vector", q["query"], K, run_id)]
    p, r = score(set(got), set(q["relevant"]), len(got))
    return {"precision": p, "recall": r, "precision_max": min(K, len(q["relevant"])) / K,
            "recall_max": min(K, len(q["relevant"])) / len(q["relevant"])}


def summarize_run(result, seconds: float) -> dict:
    urls = cited_urls(result.answer)
    return {
        "answer": result.answer, "ended_by": result.ended_by, "seconds": round(seconds, 1),
        "cited": sorted(urls), "invalid_citations": sorted(urls - result.retrieved_urls),
        "searches": sum(len(s.tool_calls) for s in result.steps),
        "queries_used": [c["input"].get("query") for s in result.steps for c in s.tool_calls],
        "turns": len(result.steps),
        "input_tokens": sum(s.input_tokens for s in result.steps), "output_tokens": sum(s.output_tokens for s in result.steps),
    }


def retrieval_scores(run: dict, relevant: set[str]) -> dict:
    codes = {c for c in map(code_from_url, run["cited"]) if c}
    p, r = score(codes, relevant, len(run["cited"]))
    valid = (len(run["cited"]) - len(run["invalid_citations"])) / len(run["cited"]) if run["cited"] else None
    return {"precision": p, "recall": r, "valid_citation_rate": valid, "n_cited": len(run["cited"])}


def behavior_check(kind: str, run: dict) -> str:
    if kind == "unrelated":
        return "pass" if run["searches"] == 0 and not run["cited"] else "fail"
    return "pass" if not run["cited"] else "review"   # cited something: a person has to read whether it is only a near miss


def cost(run: dict) -> float:
    return run["input_tokens"] * PRICE_IN + run["output_tokens"] * PRICE_OUT


async def run_all(items: list[tuple[str, dict]], runs: int, outfile: Path) -> dict:
    out, errors = defaultdict(list), 0
    for kind, q in items:
        for i in range(runs if kind == "retrieval" else 1):
            t = time.perf_counter()
            try:
                result = await run_agent(q["query"])
            except Exception as e:   # one bad run should not lose the others; stop only if everything keeps failing
                errors += 1
                out[q["id"]].append({"error": f"{type(e).__name__}: {e}"})
                print(f"  {q['id']} run {i + 1}: ERROR {type(e).__name__}: {e}")
                if errors >= 3:
                    raise SystemExit("3 errors in a row-ish; stopping so nothing more is spent")
                continue
            run = summarize_run(result, time.perf_counter() - t)
            out[q["id"]].append(run)
            outfile.write_text(json.dumps({"runs": out}, ensure_ascii=False, indent=1), encoding="utf-8")   # keep what is done if the network drops
            print(f"  {q['id']} run {i + 1}: {run['ended_by']}, {run['searches']} searches, {len(run['cited'])} cited, "
                  f"${cost(run):.3f}, {run['seconds']}s")
    return out


def report(frozen: dict, run_id: int, agent_runs: dict | None, outfile: Path | None) -> None:
    rows = []
    print(f"\n{'id':5s} {'type':20s} {'#ans':>4s} | {'fixed RAG top5 P / R':>20s} | {'agent P / R (mean of runs)':>26s} {'cited':>6s} {'searches':>8s} {'valid cite':>10s}")
    for q in frozen["retrieval"]:
        b = baseline_row(q, run_id)
        line = f"{q['id']:5s} {q['type']:20s} {len(q['relevant']):4d} | {b['precision']:9.2f} / {b['recall']:<8.2f} |"
        row = {"id": q["id"], "type": q["type"], "n_relevant": len(q["relevant"]), "baseline": b, "agent": None}
        runs = [r for r in (agent_runs or {}).get(q["id"], []) if "error" not in r]
        if runs:
            sc = [retrieval_scores(r, set(q["relevant"])) for r in runs]
            vcr = [s["valid_citation_rate"] for s in sc if s["valid_citation_rate"] is not None]
            row["agent"] = {"precision": mean(s["precision"] for s in sc), "recall": mean(s["recall"] for s in sc),
                            "cited": mean(s["n_cited"] for s in sc), "searches": mean(r["searches"] for r in runs),
                            "valid_citation_rate": mean(vcr) if vcr else None, "runs": len(runs)}
            a = row["agent"]
            line += (f" {a['precision']:12.2f} / {a['recall']:<11.2f} {a['cited']:6.1f} {a['searches']:8.1f} "
                     f"{('%.2f' % a['valid_citation_rate']) if a['valid_citation_rate'] is not None else '-':>10s}")
        print(line)
        rows.append(row)

    def avg(sel, side, key):
        v = [r[side][key] for r in sel if r[side]]
        return f"{mean(v):.3f}" if v else "-"
    print("\nby type (mean over queries):")
    groups = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
    for t, sel in [("all", rows)] + sorted(groups.items()):
        print(f"  {t:20s} n={len(sel):2d}  fixed RAG P {avg(sel, 'baseline', 'precision')} R {avg(sel, 'baseline', 'recall')}"
              f" (ceiling P {avg(sel, 'baseline', 'precision_max')} R {avg(sel, 'baseline', 'recall_max')})"
              f"  | agent P {avg(sel, 'agent', 'precision')} R {avg(sel, 'agent', 'recall')}")

    if agent_runs:
        print("\nbehavior questions:")
        for q in frozen["behavior"]:
            rs = [r for r in agent_runs.get(q["id"], []) if "error" not in r]
            if rs:
                print(f"  {q['id']} [{q['kind']}] {q['query']}: {behavior_check(q['kind'].split(',')[0], rs[0])}"
                      f"  (searches {rs[0]['searches']}, cited {len(rs[0]['cited'])})")
        every = [r for rs in agent_runs.values() for r in rs if "error" not in r]
        print(f"\nruns {len(every)} | ended_by {dict(Counter(r['ended_by'] for r in every))} | "
              f"tokens in/out {sum(r['input_tokens'] for r in every)}/{sum(r['output_tokens'] for r in every)} | "
              f"cost ${sum(cost(r) for r in every):.2f} | mean {mean(r['seconds'] for r in every):.0f}s per run")
        if outfile:
            outfile.write_text(json.dumps({"runs": agent_runs, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"saved {outfile}")
    print("\nNote: the fixed RAG always returns 5 posts, so it cannot decline an unrelated or an unsaved topic; "
          "the behavior questions have no baseline for that reason.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="runs per retrieval query (behavior queries run once)")
    ap.add_argument("--only", help="comma-separated ids, e.g. a001,b002")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--yes", action="store_true", help="actually call the agent (spends API credit)")
    args = ap.parse_args()

    frozen = load_frozen()
    run_id = int(os.environ["SEARCH_RUN_ID"])
    only = set(args.only.split(",")) if args.only else None
    items = [("retrieval", q) for q in frozen["retrieval"]] + [("behavior", q) for q in frozen["behavior"]]
    items = [(k, q) for k, q in items if not only or q["id"] in only]

    agent_runs, outfile = None, None
    if not args.baseline_only:
        n = sum(args.runs if k == "retrieval" else 1 for k, _ in items)
        print(f"plan: {n} agent runs (about ${n * EST_COST_PER_RUN:.1f} at the pessimistic estimate, usually about half)")
        if not args.yes:
            print("not started: add --yes to spend it, or --baseline-only for the free part")
            return
        outfile = Path(__file__).parent / f"agent_results_{time.strftime('%Y%m%d_%H%M%S')}.json"
        agent_runs = asyncio.run(run_all(items, args.runs, outfile))
    shown = dict(frozen, retrieval=[q for k, q in items if k == "retrieval"], behavior=[q for k, q in items if k == "behavior"])
    report(shown, run_id, agent_runs, outfile if agent_runs else None)


if __name__ == "__main__":
    main()
