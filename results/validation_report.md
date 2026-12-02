# Pipeline validation: RETECO sub-track 2a

Read-only review of branch `rahul/dense-run` (commit 4a29762, includes the merged reranker from PR #7) plus the uncommitted dense + fusion work, 2026-11-26. No LLM calls were made. The reranker's dev run could not be checked end to end because its run files and LLM scores are only on Himanshu's machine; he is sharing them.

Update 2026-11-28: PR #10 committed the reranker's per-turn LLM scores and dev runs, and `run_rerank.py --reuse-scores` rebuilds dev 0.5217 with no API key (verified). Findings 3 and 5 are fixed; an overwrite guard was added (row 8).

## Findings (most severe first)

| # | Severity | Finding | Action | Status |
|---|---|---|---|---|
| 1 | High | **Doc IDs leak gold labels.** In drones, hardware, law, medicalsciences and politics, 98-99% of doc IDs contain `neg` and no gold ID does; gold IDs are `<domain>_<conv_id>_doc_N`, and the conversation ID is part of the topic ID. An ID-only rule finds 100% of a turn's gold documents (39-55% precision). Our retrieval and reranking never use IDs (the reranker shows passages by number), so reported scores are clean. | **2c must keep doc IDs in files but never show them in LLM prompts**: `top5.jsonl` keeps `doc_id`, and the 2c generator must refer to passages by number. Add a check that no prompt contains a doc ID. Consider asking the organisers whether the hidden test uses the same naming. | Open |
| 2 | High | **No test-time path.** `SPLITS = ("train", "dev")` in `src/data.py`, and every retrieval script (`eval_queries`, `dense_retrieval`, `fuse_runs`, `run_rerank`) loads qrels and scores before finishing, so the hidden test (~200 turns, no qrels) cannot be run. Topic IDs repeat across domains, so a single submission file needs domain-aware IDs or one file per domain (official format not yet released). | Add a `test` split and a no-qrels mode that only writes runs. | Addressed: test-time mode + `make_submission.py` (see "Test-time mode check"); combined submission file pending the official format |
| 3 | Medium | **Best result not reproducible from the repo.** The reranker's 0.5217 dev run depends on LLM scores that exist only in a local cache; Haiku runs at its default temperature, so a re-run (about $1.20) gives different scores. | Commit the per-turn LLM scores (JSON) or the run files. | **Fixed** (PR #10): per-turn scores in `results/rerank_scores/` and the dev runs are committed; `--reuse-scores` rebuilds 0.5217 with no API key or cost. A full live re-run gave 0.5200 (run-to-run variance). |
| 4 | Medium | **Dense truncation drops the note.** bge-small reads 512 tokens and the reason note comes last in `rw2+reason+hist`: 19% of dev queries exceed the limit, the note is cut entirely in 73 dev turns (9%) and partly in 90 more (train: 10% entirely). | For dense, put the note before the history or cut the oldest history first; re-tune on train only. | Open |
| 5 | Medium | **Reranker hides API failures.** `run_rerank.py` treats every exception (auth, exhausted retries) as "keep BM25 order", so a failed run looks valid; only `turns_without_usable_scores` in the report shows it. | Re-raise non-`LLMError` exceptions, as `run_rewrite.py` does. | **Fixed** (PR #10): BM25 order is kept only for an `LLMError` (refused or empty reply); any other exception stops the run. |
| 6 | Medium | **Fused-run ties broken by doc ID.** pytrec_eval compares scores at about float32 precision, so the 1e-10 tie-break in `fuse_runs.py` was invisible and 22 of 858 fused dev turns were ordered by doc ID (which, per finding 1, is not neutral). | Fused runs now write rank-derived scores (1000 - rank); pytrec_eval agrees with the official rank-based scorer on every turn. | **Fixed**: train 0.5305 -> 0.5302, dev 0.5030 -> 0.5035; selection unchanged (margin 0.0027 > 0.002) |
| 7 | Low | BM25 tuning used k1=0.9, b=0.6 on dev, the train-best for turn+history; for rw2+reason+hist the train-best is k1=0.6, b=0.75 (0.5063 vs 0.5061), and the rule is not written down (dev -0.003, p=0.45, so keeping untuned BM25 stands). The dense and BM25 caches never invalidate (stale if data or `MAX_TOKENS` change), and fp16 dense vectors cause exact score ties (about 90 dev turns). The 220-turn reranker sample report shows $0 (re-run from cache), so its original cost is unrecorded; recorded reranker spend is at least $2.02. | Document the BM25 rule; key caches by model, settings and data; keep cost reports from first runs. | Open |
| 8 | Safeguard | **Saved reranker scores could be overwritten.** Any `run_rerank.py` run without `--reuse-scores` rewrote `results/rerank_scores/<run>/<split>/`, including `--sample` runs, which save to the same folder as full runs. | Stop before any LLM call when saved scores exist, unless `--reuse-scores`, `--run-name` or `--overwrite-scores` is given. | **Added** in PR "Add results overview and reranker overwrite guard"; tested with no API key: full and `--sample` runs stop, `--reuse-scores` still rebuilds 0.5217. |
| 9 | Low | **"Byte-identical" holds on the same platform only.** BM25 runs rebuilt on Windows (x86) differ from the committed macOS (Apple silicon) files in the last digit of some scores (max relative difference 3e-7, 27,680 of 85,800 dev lines); 17 lines swap near-tied documents, none inside any top 10. The reranker runs, submission files (columns 1-5) and every results CSV were identical, and dev nDCG@10 is unchanged (0.4779 BM25, 0.5217 reranker). | Read the byte-identical checks above as same-platform; compare rankings or scores, not bytes, across machines. | Noted (checked on Windows, 2026-11-30) |
| 10 | Safeguard | **Committed query files could be overwritten.** `run_rewrite.py` rewrote `queries/<variant>/<split>/` on every run; on a machine without the original LLM cache, `make_submission.py` made paid calls and replaced the committed rewrites and notes. | Stop before any LLM call when query files exist, unless `--reuse-queries` or `--overwrite-queries` is given. | **Added** in PR #13; tested with no API key on Windows: the guard stops, `--reuse-queries` rebuilds dev 0.5217, a fresh split with no query files still runs. |

## Verified

- `check_data.py` passes; `Turn` carries only the six allowed fields; the rewrite, reason and rerank prompts use only the query and history (plus passage text for the reranker).
- `uv lock --check` passes; `requirements.txt` has the same 171 pinned versions as `uv.lock` (only marker spelling differs, from a different uv version).
- All 23 local train/dev run files: every turn present, 100 unique valid doc IDs, ranks 1-100, scores never increasing; every `results/<run>_<split>.csv` reproduces from its run files within 5e-7.
- `tune_bm25.py` matches `eval_queries.py` exactly at k1=0.9, b=0.4; the official baselines reproduce (dev 0.1827 / 0.4379, train 0.1837 / 0.4539).
- pytrec_eval and the official rank-based scorer differ by at most 0.0009 macro on single runs (tie handling only) and not at all on fused runs.
- Every decision was made on train and run on dev once: rewrite and reason prompts, query variants, dense variant, fusion setting, reranker alpha, BM25 k1/b.
- Repeated topic IDs across domains are handled per domain in every script.
- Note: `queries/*+hist/` is gitignored; only `queries/rewrite-v1/` and `queries/reason-v1/` are tracked, and the built variants are regenerated with `scripts/build_queries.py`.

## Test-time mode check (dev rehearsal), 2026-11-29

The final system was run end to end on dev as if it were the unlabelled test split:

```bash
ANTHROPIC_API_KEY= uv run python scripts/make_submission.py --split dev --no-eval --reuse-scores
```

- **0 API calls**: all 647 rewrite-v1 and 858 reason-v1 requests came from the LLM cache (checked before the run), the reranker used `--reuse-scores`, and the API key was empty so any cache miss would have failed rather than cost money. The LLM cache stayed at 5,245 entries and the 134 checksummed tracked files (rewrites, notes, BM25 and reranker runs, saved scores, reports, CSVs) were unchanged.
- **Reranker run byte-identical**: the regenerated `runs/rw2+reason+hist+rerank-v1-a0.3/dev/` matches the committed reference in 11/11 files.
- **Submission files**: columns 1-5 of `submission/dev/<domain>.trec` are byte-identical to the reference in 11/11 files; column 6 is `RUN_ID` (`teamname-rerank`) by design, and with the run ID swapped back all 11 files are byte-identical.
- **Score**: 0.521686 macro nDCG@10 (reported 0.5217), computed with the `eval_queries.py` code; the labels were loaded only after the files existed.
- **Official `format_checker.py`** (starter kit commit 7ee8acf, with `--qrels` and `--corpus --doc-key doc_id`): 11/11 VALID, 0 errors, 0 warnings, 858 topics, 85,800 lines.
- This adds the test-time path asked for in finding 2; the single combined submission file is still a TODO until the official format is published.

## Final 2a check, 2026-11-29

Fresh copy of branch `rahul/test-mode` (HEAD 188a308) plus its uncommitted changes, `uv sync`, data linked, LLM cache copied in; every command ran with `ANTHROPIC_API_KEY` empty (0 API calls, $0), and all outputs stayed in the scratch copy, which was then deleted. Per-run CSVs (12) and the three `compare_runs.py` outputs (table, by-turn, significance; run with `check_*` prefixes) were byte-identical to the committed files.

| claimed | reproduced | match |
|---|---|---|
| BM25 turn, dev 0.1827 | 0.1827 | yes |
| BM25 turn+history, dev 0.4379 | 0.4379 | yes |
| BM25 turn, train 0.1837 | 0.1837 | yes |
| BM25 turn+history, train 0.4539 | 0.4539 | yes |
| BM25 rewrite-v1, dev 0.3341 | 0.3341 | yes |
| BM25 rw2+hist, dev 0.4485 | 0.4485 | yes |
| BM25 reason+hist, dev 0.4777 | 0.4777 | yes |
| BM25 rw2+reason+hist, dev 0.4779 | 0.4779 | yes |
| Dense rw2+reason+hist, dev 0.4211 (committed run files, scored only) | 0.4211 | yes |
| Fusion k=1, w=0.6, dev 0.5035 | 0.5035 | yes |
| Fusion k=1, w=0.6, train 0.5302 | 0.5302 | yes |
| Reranker alpha=0.3, `--reuse-scores`, dev 0.5217 | 0.5217 | yes |
| p, `final_dev`: baseline-turn 0.0001 | 0.0001 | yes |
| p, `final_dev`: rewrite-v1 0.0001 | 0.0001 | yes |
| p, `final_dev`: rw2+hist 0.0009 | 0.0009 | yes |
| p, `final_dev`: reason+hist 0.0001 | 0.0001 | yes |
| p, `final_dev`: rw2+reason+hist 0.0001 | 0.0001 | yes |
| p, `final_fusion_dev`: baseline-turn 0.0001 | 0.0001 | yes |
| p, `final_fusion_dev`: rw2+reason+hist 0.0001 | 0.0001 | yes |
| p, `final_fusion_dev`: dense rw2+reason+hist 0.185581 | 0.185581 | yes |
| p, `final_fusion_dev`: fusion k1-w0.6 0.0001 | 0.0001 | yes |
| p, `rerank_dev`: rw2+reason+hist 0.0001 | 0.0001 | yes |
| p, `rerank_dev`: reranker alpha=0.3 0.0001 | 0.0001 | yes |
| Test-time run (`make_submission.py --split dev --no-eval --reuse-scores`): 0 API calls | 0 | yes |
| Submission columns 1-5 identical to the committed reranker run (column 6 = `RUN_ID`) | 11/11 files | yes |
| Submission scored afterwards: 0.5217 | 0.521686 | yes |
| Official `format_checker.py` on the submission: 11/11 VALID | 11/11 VALID, 0 errors, 0 warnings | yes |

**Leakage (D):** 50 random dev turns (seed 2027, 9 domains); 137 prompts built with the pipeline code (37 rewrite, since turn 1 sends none; 50 reason; 50 rerank on the actual BM25 top 30). None contains the turn's answer (full or first 80 characters), its `subquestion_reasoning`, a gold doc ID or any of the 474,048 corpus doc IDs.

**Repo hygiene (E):** `.env` and `cache/` are not tracked; no tracked file contains `sk-ant`; the largest tracked file is 3.4 MB (none over 20 MB); 13/13 `.gitignore` checks behave as intended (`runs/*` ignored except the dense run, BM25 `rw2+reason+hist` dev and reranker dev; their train folders, `queries/*+hist/`, `submission/dev/`, `cache/` and `.env` ignored; `submission/test/` trackable); `uv lock --check` passes.

**Status items (F):**

| item | status | evidence |
|---|---|---|
| Test split | done | `SPLITS` includes `test`, `TURNS_FILE` is the one layout constant, no-qrels mode in all 7 scripts, dev rehearsal above; waiting for the test data (Jan 10) |
| Official format checker | done on dev | 11/11 VALID above; repeat on `submission/test/` (SETUP.md "Test-time run", step 4) |
| Submission format | per-domain done; combined file open | TODO in `scripts/make_submission.py`; needs the official format |
| Ask the organisers about test doc IDs | closed | the organisers' Oct 17 news says IDs are not a signal and test documents are new (as reported by the team, not re-checked here); the system never uses IDs: no doc ID in any prompt (D) and retrieval reads document text only |
| Top-5 for 2c from the reranker run | open, only if 2c is a go | not exported yet (the only `top5.jsonl` is from the fusion run, gitignored); `uv run python scripts/export_top5.py rw2+reason+hist+rerank-v1-a0.3 --split dev`; that folder is a `.gitignore` exception, so its `top5.jsonl` (about 11 MB) would be committable; 2c prompts must not show doc IDs (finding 1) |

**Verdict:** sub-track 2a is complete for dev. Every reported number reproduces exactly from a fresh copy at zero cost, the significance tests match, prompts are leak-free, and the test-time path produces valid, correctly scored submission files. Still open: running `make_submission.py --split test` when the test data is released (Jan 10) and re-checking its files; the combined submission file once the official format is published; the 2c top-5 export, if 2c goes ahead; and the remaining open findings 1 (2c prompts must hide doc IDs), 4 (dense truncation, which affects only the dense and fusion runs, not the final reranker system) and 7 (low).
