"""Evaluate retrieval on eval/queries.json: per-query precision@K and recall@K, averaged separately for semantic and keyword queries.

Usage:
  python -m eval.run_eval --run RUN_ID [--mode vector|keyword|hybrid] [--k 5] [--worst 8]
  python -m eval.run_eval --run RUN_ID --mode vector --compare hybrid     # per-query wins and losses
  python -m eval.run_eval --run RUN_ID --queries holdout.json ...          # frozen hold-out set (checksum verified)

  precision@K = relevant posts in the top K / K
  recall@K    = relevant posts in the top K / all relevant posts for that query
A query can hit at most min(K, #relevant) posts, so both metrics have a ceiling (a single-answer query caps precision at 1/K).
The report prints the ceilings too; the failure list shows only queries that fall short of their ceiling.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from app.hybrid import MODES, search_by_mode


def load_queries(name: str) -> list[dict]:
    """Load a query file. If a .sha256 file sits next to it, refuse to run when the contents changed.

    Files without a "type" (the hold-out set) are grouped by how many relevant posts a query has,
    because single-answer queries can only score 0 or 1 and say little on their own.
    """
    path = Path(__file__).parent / name
    raw = path.read_bytes()
    checksum = path.with_name(path.name + ".sha256")
    if checksum.exists():
        expected = checksum.read_text().split()[0]
        if hashlib.sha256(raw).hexdigest() != expected:
            raise SystemExit(f"{name} does not match {checksum.name}: the labels changed after freezing")
    queries = json.loads(raw.decode("utf-8"))
    for q in queries:
        q.setdefault("type", "3+ answers" if len(q["relevant"]) >= 3 else "1-2 answers")
    return queries


def evaluate(mode: str, run_id: int, k: int, queries: list[dict]) -> list[dict]:
    rows = []
    for q in queries:
        got = [code for code, _ in search_by_mode(mode, q["query"], k, run_id)]
        rel = set(q["relevant"])
        hit = sum(1 for c in got if c in rel)
        best = min(k, len(rel))  # the most this query can possibly hit
        rows.append({**q, "hit": hit, "best": best, "precision": hit / k, "recall": hit / len(rel),
                     "precision_max": best / k, "recall_max": best / len(rel)})
    return rows


def by_type(rows: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
    return groups


def mean(rows: list[dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows)


def print_summary(rows: list[dict], k: int) -> None:
    groups = by_type(rows)
    if len(groups) > 1 and "all" not in groups:
        groups = {"all": rows, **groups}
    for t, rs in groups.items():
        print(f"  {t:<9} queries {len(rs):>3}   precision@{k} = {mean(rs, 'precision'):.3f} (ceiling {mean(rs, 'precision_max'):.3f})"
              f"   recall@{k} = {mean(rs, 'recall'):.3f} (ceiling {mean(rs, 'recall_max'):.3f})")


def print_worst(rows: list[dict], n: int) -> None:
    failed = [r for r in rows if r["hit"] < r["best"]]
    print(f"\n{len(failed)} queries fall short of their ceiling; weakest {n} (by hit ratio):")
    for r in sorted(failed, key=lambda r: (r["hit"] / r["best"], r["id"]))[:n]:
        print(f"  {r['id']} [{r['type']}] {r['query']}  hit {r['hit']}/{r['best']} (max possible {r['best']}, {len(r['relevant'])} relevant in total)")


def print_comparison(base: list[dict], other: list[dict], base_mode: str, other_mode: str) -> None:
    """Same queries, two systems: count the queries that got better, worse or stayed the same."""
    print(f"\nPer-query comparison, {base_mode} -> {other_mode} (by number of relevant posts in the top K):")
    pairs = list(zip(base, other))
    for t in by_type(base):
        group = [(a, b) for a, b in pairs if a["type"] == t]
        better = sum(b["hit"] > a["hit"] for a, b in group)
        worse = sum(b["hit"] < a["hit"] for a, b in group)
        print(f"  {t:<9} improved {better:>2}   worse {worse:>2}   unchanged {len(group) - better - worse:>2}   (of {len(group)})")
    changed = [(a, b) for a, b in pairs if a["hit"] != b["hit"]]
    if changed:
        print("  changed queries:")
        for a, b in sorted(changed, key=lambda p: (p[1]["hit"] - p[0]["hit"], p[0]["id"])):
            sign = "+" if b["hit"] > a["hit"] else "-"
            print(f"    {sign} {a['id']} [{a['type']}] {a['query']}   {a['hit']} -> {b['hit']} of max {a['best']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--mode", choices=MODES, default="vector")
    ap.add_argument("--compare", choices=MODES, help="also evaluate this mode and compare it query by query with --mode")
    ap.add_argument("--queries", default="queries.json", help="query file inside eval/")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--worst", type=int, default=8, help="how many of the weakest queries to list")
    args = ap.parse_args()

    queries = load_queries(args.queries)
    rows = evaluate(args.mode, args.run, args.k, queries)
    print(f"run_id={args.run}  K={args.k}  mode={args.mode}")
    print_summary(rows, args.k)

    if args.compare:
        other = evaluate(args.compare, args.run, args.k, queries)
        print(f"\nmode={args.compare}")
        print_summary(other, args.k)
        print_comparison(rows, other, args.mode, args.compare)
    else:
        print_worst(rows, args.worst)


if __name__ == "__main__":
    main()
