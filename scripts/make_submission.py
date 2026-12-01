"""Run the final 2a system for a split (rewrite + note queries, BM25 top 100, LLM rerank of the top 30) and write submission/<split>/."""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data import DOMAINS, SPLITS, iter_corpus, load_turns  # noqa: E402

RUN_ID = "SemEval_Team_5-rerank"  # run tag written in column 6 of every submission line
QUERY_VARIANT = "rw2+reason+hist"  # BM25 query: rewrite x2 + turn + history + LLM note (chosen on train)
RERANK_VARIANT = "rerank-v1"  # listwise LLM reranker prompt, prompts/rerank_v1.txt
ALPHA = 0.3  # LLM weight in the rerank fusion, chosen on a 700-turn train sample
DEPTH = 100  # documents per turn in every run file
RERANK_RUN = f"{QUERY_VARIANT}+{RERANK_VARIANT}-a{ALPHA:g}"  # the reranker's run folder under runs/
SUBMISSION_DIR = REPO_ROOT / "submission"
# TODO: one combined run file once the official format is published; topic IDs repeat across domains, so it needs domain-aware IDs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--no-eval", action="store_true", help="never score, even on a split with qrels (a rehearsal without labels)")
    parser.add_argument("--reuse-scores", action="store_true", help="rebuild the reranker from saved LLM scores (no reranker API calls)")
    parser.add_argument("--overwrite-scores", action="store_true", help="replace saved reranker scores, e.g. to finish a failed run")
    parser.add_argument("--reuse-queries", action="store_true", help="keep the committed rewrite and note query files (no LLM calls for queries)")
    parser.add_argument("--overwrite-queries", action="store_true", help="replace the rewrite and note query files, e.g. to finish a failed run")
    parser.add_argument("--run-id", default=RUN_ID, help=f"run tag for column 6 (default {RUN_ID})")
    return parser.parse_args()


def step(script: str, *args: str) -> None:
    """Run one pipeline script with this Python interpreter; any failure stops the whole run."""
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    result = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / script), *args], cwd=REPO_ROOT)
    if result.returncode:
        sys.exit(f"stopped: {script} failed (exit {result.returncode}); see its message above")


def write_submission(split: str, run_id: str) -> None:
    """Copy runs/<RERANK_RUN>/<split>/<domain>.trec to submission/<split>/, with run_id as the run tag."""
    out_dir = SUBMISSION_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        source = REPO_ROOT / "runs" / RERANK_RUN / split / f"{domain}.trec"
        rows = [line.split("\t") for line in source.read_text(encoding="utf-8").splitlines()]
        if bad := [n for n, r in enumerate(rows, 1) if len(r) != 6]:
            sys.exit(f"{source}: line {bad[0]} does not have 6 tab-separated columns")
        lines = ["\t".join([*r[:5], run_id]) + "\n" for r in rows]
        (out_dir / f"{domain}.trec").write_text("".join(lines), encoding="utf-8", newline="\n")


def check_submission(split: str, run_id: str) -> tuple[list[str], int, int]:
    """Return (problems, turns, lines): every turn present, DEPTH unique corpus docs, ranks 1-DEPTH, 6 columns."""
    problems, n_turns, n_lines = [], 0, 0
    for domain in DOMAINS:
        path = SUBMISSION_DIR / split / f"{domain}.trec"
        turns = {t.topic_id for t in load_turns(split, domain)}
        corpus = {doc_id for doc_id, _ in iter_corpus(domain)}
        rows: dict[str, list[tuple[int, str, float]]] = {}
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            n_lines += 1
            cols = line.split("\t")
            if len(cols) != 6 or cols[1] != "Q0" or cols[5] != run_id:
                problems.append(f"{domain}:{n}: expected 6 tab-separated columns with Q0 and run ID {run_id!r}")
                continue
            try:
                rows.setdefault(cols[0], []).append((int(cols[3]), cols[2], float(cols[4])))
            except ValueError:
                problems.append(f"{domain}:{n}: rank must be an integer and score a number")
        if missing := sorted(turns - set(rows)):
            problems.append(f"{domain}: {len(missing)} turns missing, e.g. {missing[:3]}")
        if unknown := sorted(set(rows) - turns):
            problems.append(f"{domain}: {len(unknown)} topic IDs that are not {split} turns, e.g. {unknown[:3]}")
        for qid, ranked in rows.items():
            ranked.sort()
            docs, scores = [d for _, d, _ in ranked], [s for _, _, s in ranked]
            if [r for r, _, _ in ranked] != list(range(1, DEPTH + 1)):
                problems.append(f"{domain}/{qid}: ranks are not exactly 1-{DEPTH}")
            elif len(set(docs)) != DEPTH:
                problems.append(f"{domain}/{qid}: {len(set(docs))} unique docs, expected {DEPTH}")
            elif not set(docs) <= corpus:
                problems.append(f"{domain}/{qid}: doc IDs not in the {domain} corpus")
            elif any(b > a for a, b in zip(scores, scores[1:])):
                problems.append(f"{domain}/{qid}: score increases with rank")
        n_turns += len(turns)
    return problems, n_turns, n_lines


def main() -> int:
    args = parse_args()
    if args.reuse_scores and args.overwrite_scores:
        sys.exit("--reuse-scores and --overwrite-scores cannot be combined")
    if args.reuse_queries and args.overwrite_queries:
        sys.exit("--reuse-queries and --overwrite-queries cannot be combined")
    split, flags = args.split, ["--no-eval"] if args.no_eval else []
    query_flags = [*flags, *(["--reuse-queries"] if args.reuse_queries else []), *(["--overwrite-queries"] if args.overwrite_queries else [])]
    step("run_rewrite.py", "--variant", "rewrite-v1", "--split", split, *query_flags)
    step("run_rewrite.py", "--variant", "reason-v1", "--split", split, *query_flags)
    step("build_queries.py", "--split", split, "--variants", QUERY_VARIANT, *flags)
    step("eval_queries.py", f"queries/{QUERY_VARIANT}/{split}", "--split", split, *flags)
    rerank_flags = [*flags, *(["--reuse-scores"] if args.reuse_scores else []), *(["--overwrite-scores"] if args.overwrite_scores else [])]
    step("run_rerank.py", "--base-run", QUERY_VARIANT, "--variant", RERANK_VARIANT, "--split", split, "--alphas", f"{ALPHA:g}", *rerank_flags)

    write_submission(split, args.run_id)
    problems, n_turns, n_lines = check_submission(split, args.run_id)
    print(f"\nsubmission/{split}/: {len(DOMAINS)} files, {n_turns} turns, {n_lines} lines, run ID {args.run_id!r}")
    for problem in problems[:20]:
        print(f"  PROBLEM {problem}")
    print("check:", f"FAILED ({len(problems)} problems)" if problems else
          f"OK (all turns present, {DEPTH} unique corpus docs per turn, ranks 1-{DEPTH}, 6 columns)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
