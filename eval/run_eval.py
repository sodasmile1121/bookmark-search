"""Evaluate retrieval on eval/queries.json: per-query precision@K and recall@K, averaged separately for semantic and keyword queries.

Usage: python -m eval.run_eval --run RUN_ID [--k 5] [--worst 8]
  precision@K = relevant posts in the top K / K
  recall@K    = relevant posts in the top K / all relevant posts for that query
A query can hit at most min(K, #relevant) posts, so both metrics have a ceiling (a single-answer query caps precision at 1/K).
The report prints the ceilings too; the failure list shows only queries that fall short of their ceiling.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from app.search import search


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--worst", type=int, default=8, help="how many of the weakest queries to list")
    args = ap.parse_args()

    queries = json.loads((Path(__file__).parent / "queries.json").read_text(encoding="utf-8"))
    rows = []
    for q in queries:
        got = [code for code, _ in search(q["query"], args.k, args.run)]
        rel = set(q["relevant"])
        hit = sum(1 for c in got if c in rel)
        best = min(args.k, len(rel))  # the most this query can possibly hit
        rows.append({**q, "hit": hit, "best": best, "precision": hit / args.k, "recall": hit / len(rel),
                     "precision_max": best / args.k, "recall_max": best / len(rel)})

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    print(f"run_id={args.run}  K={args.k}")
    for t, rs in by_type.items():
        p = sum(r["precision"] for r in rs) / len(rs)
        rc = sum(r["recall"] for r in rs) / len(rs)
        pm = sum(r["precision_max"] for r in rs) / len(rs)
        rm = sum(r["recall_max"] for r in rs) / len(rs)
        print(f"  {t:<9} queries {len(rs):>3}   precision@{args.k} = {p:.3f} (ceiling {pm:.3f})   recall@{args.k} = {rc:.3f} (ceiling {rm:.3f})")

    failed = [r for r in rows if r["hit"] < r["best"]]
    print(f"\n{len(failed)} queries fall short of their ceiling; weakest {args.worst} (by hit ratio):")
    for r in sorted(failed, key=lambda r: (r["hit"] / r["best"], r["id"]))[: args.worst]:
        print(f"  {r['id']} [{r['type']}] {r['query']}  hit {r['hit']}/{r['best']} (max possible {r['best']}, {len(r['relevant'])} relevant in total)")


if __name__ == "__main__":
    main()
