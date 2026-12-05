"""
Error analysis numbers for the paper (Section 5.5), on dev.

For each run this computes:
  - recall at 10, 30 and 100 (share of a turn's relevant passages that are in the top k, averaged over turns)
  - how many turns have no relevant passage at all in the top 30 (the reranker can never fix these)
  - how many turns get nDCG@10 = 0, overall and per domain

nDCG@10 is scored from the run files exactly like eval_queries.py does, so the numbers line up with the results tables.
The runs must exist first under runs/<run>/dev/ (see results/README.md "Reproduce"):
  baseline-turn-history (eval_queries.py --baseline turn+history), rw2+reason+hist (committed),
  rw2+reason+hist__rrf-bm25-dense-k1-w0.6 (fuse_runs.py) and rw2+reason+hist+rerank-v1-a0.3 (committed).

Example:
    uv run python scripts/error_analysis.py
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_queries import REPO_ROOT, read_run

import pytrec_eval
from src.data import DOMAINS, load_qrels

RUNS = {
    "baseline-turn-history": "official baseline (B2)",
    "rw2+reason+hist": "BM25 with our queries",
    "rw2+reason+hist__rrf-bm25-dense-k1-w0.6": "BM25 + dense fusion",
    "rw2+reason+hist+rerank-v1-a0.3": "final system (reranker)",
}


def ranked_docs(run):
    """Turn {topic: {doc: score}} into {topic: [doc, ...]} in score order (ties keep file order)."""
    return {q: [d for d, _ in sorted(docs.items(), key=lambda x: -x[1])] for q, docs in run.items()}


def main():
    qrels = load_qrels("dev")
    summary_rows, domain_rows = [], []

    for run_name, label in RUNS.items():
        recall = {10: [], 30: [], 100: []}
        no_gold_in_30 = 0
        zero_ndcg = {}
        n_turns = 0

        for domain in DOMAINS:
            path = REPO_ROOT / "runs" / run_name / "dev" / f"{domain}.trec"
            if not path.exists():
                sys.exit(f"missing {path.relative_to(REPO_ROOT)}, build this run first (see the docstring)")
            run = read_run(path)
            ranked = ranked_docs(run)
            per_turn = pytrec_eval.RelevanceEvaluator(qrels[domain], {"ndcg_cut.10"}).evaluate(run)

            zero_ndcg[domain] = 0
            for topic, docs in qrels[domain].items():
                gold = {d for d, rel in docs.items() if rel > 0}
                top = ranked.get(topic, [])
                for k in recall:
                    recall[k].append(len(gold & set(top[:k])) / len(gold))
                if not gold & set(top[:30]):
                    no_gold_in_30 += 1
                if per_turn.get(topic, {}).get("ndcg_cut_10", 0.0) == 0.0:
                    zero_ndcg[domain] += 1
                n_turns += 1

        total_zero = sum(zero_ndcg.values())
        summary_rows.append({
            "run": run_name, "description": label, "turns": n_turns,
            "recall@10": round(sum(recall[10]) / n_turns, 6),
            "recall@30": round(sum(recall[30]) / n_turns, 6),
            "recall@100": round(sum(recall[100]) / n_turns, 6),
            "turns_no_relevant_in_top30": no_gold_in_30,
            "share_no_relevant_in_top30": round(no_gold_in_30 / n_turns, 6),
            "turns_ndcg10_zero": total_zero,
            "share_ndcg10_zero": round(total_zero / n_turns, 6),
        })
        for domain in DOMAINS:
            domain_rows.append({"run": run_name, "domain": domain, "turns": len(qrels[domain]),
                                "turns_ndcg10_zero": zero_ndcg[domain],
                                "share_ndcg10_zero": round(zero_ndcg[domain] / len(qrels[domain]), 6)})

    out = REPO_ROOT / "results"
    for name, rows in [("error_analysis_dev.csv", summary_rows), ("error_analysis_by_domain_dev.csv", domain_rows)]:
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote results/{name}")

    print(f"\n{'run':<42} {'R@10':>6} {'R@30':>6} {'R@100':>6} {'no rel@30':>10} {'nDCG=0':>8}")
    for r in summary_rows:
        print(f"{r['run']:<42} {r['recall@10']:>6.3f} {r['recall@30']:>6.3f} {r['recall@100']:>6.3f} "
              f"{r['share_no_relevant_in_top30']:>10.1%} {r['share_ndcg10_zero']:>8.1%}")
    final = [r for r in domain_rows if r["run"] == "rw2+reason+hist+rerank-v1-a0.3"]
    print("\nfinal system, nDCG@10 = 0 by domain:",
          ", ".join(f"{r['domain']} {r['share_ndcg10_zero']:.0%}" for r in final))


if __name__ == "__main__":
    main()
