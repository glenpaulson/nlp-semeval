# Results overview: RETECO sub-track 2a (conversational retrieval)

Every number below is copied from a file in `results/` (rounded to 4 decimals); "—" means no file has it.

## Main results

nDCG@10, macro-averaged over the 11 domains. Δ and p-value are against BM25 turn+history on dev (858 turns).

| Stage | Run | Train macro | Dev macro | Δ vs turn+history | p-value | Source file |
|---|---|---:|---:|---:|---:|---|
| BM25 | `baseline-turn` (current turn only) | 0.1837 | 0.1827 | −0.2552 | 0.0001 | `final_dev_significance.csv` |
| BM25 | `baseline-turn-history` (official baseline) | 0.4539 | 0.4379 | — (reference) | — | `baseline-turn-history_train.csv`, `_dev.csv` |
| BM25 | `rewrite-v1` | 0.3474 | 0.3341 | −0.1038 | 0.0001 | `final_dev_significance.csv` |
| BM25 | `rw2+hist` | 0.4638 | 0.4485 | +0.0106 | 0.0009 | `final_dev_significance.csv` |
| BM25 | `reason+hist` | 0.5005 | 0.4777 | +0.0398 | 0.0001 | `final_dev_significance.csv` |
| BM25 | `rw2+reason+hist` | 0.5007 | 0.4779 | +0.0400 | 0.0001 | `final_dev_significance.csv` |
| Dense (bge-small) | `baseline-turn-history__dense-bge-small` | 0.4120 | 0.3754 | — | — | `baseline-turn-history__dense-bge-small_train.csv`, `_dev.csv` |
| Dense (bge-small) | `rw2+reason+hist__dense-bge-small` | 0.4629 | 0.4211 | −0.0167 | 0.1856 | `final_fusion_dev_significance.csv` |
| Fusion | `rw2+reason+hist__rrf-bm25-dense-k1-w0.6` (BM25 + dense RRF, k=1, w=0.6) | 0.5302 | 0.5035 | +0.0657 | 0.0001 | `final_fusion_dev_significance.csv` |
| LLM reranker | `rw2+reason+hist+rerank-v1-a0.3` (BM25 `rw2+reason+hist` top 30, alpha=0.3) | 0.5521 (700-turn train sample) | 0.5217 | +0.0838 | 0.0001 | `rerank_dev_significance.csv`; train: `rw2+reason+hist+rerank-v1_train_sample700.csv` |

- p = 0.0001 is the smallest value possible with 10,000 permutations (read it as p ≤ 0.0001).
- Run-to-run variance of the reranker: a full live re-run with fresh LLM calls and the same settings gave 0.5200 (`live-check_dev.csv`) vs 0.5217.
- Run-to-run variance of the whole pipeline: two fresh end-to-end runs with an empty cache (rewrites, notes and reranker all regenerated) gave 0.5132 and 0.5142, still +0.075 and +0.076 over the baseline; see `fresh_reruns_dev.md` (numbers only, those runs were not kept).

## Key findings

- Rewriting alone hurts: BM25 `rewrite-v1` scores 0.3341 vs 0.4379 for turn+history (−0.1038).
- The LLM note is the main query gain: `reason+hist` +0.0398; the rewrite adds almost nothing on top (`rw2+reason+hist` +0.0400; train 0.5007 vs 0.5005).
- Dense alone is weaker than BM25 (0.4211 vs 0.4779 for the same query) but better in BM25's weak domains: medicalsciences 0.3069 vs 0.1875, politics 0.4014 vs 0.3451.
- Fusion helps BM25's weak domains (law 0.3870 to 0.4507, medicalsciences 0.1875 to 0.2633, politics 0.3451 to 0.4077) and costs a little where BM25 is strong (earth_science 0.6990 to 0.6773); +0.0256 over BM25 alone.
- The reranker is the best system (0.5217) and recovers the domains where note queries fell below turn+history: hardware 0.2989 to 0.3811 (turn+history 0.3378), drones 0.2741 to 0.3205 (0.2954); it loses on earth_science (0.6990 to 0.6581).
- Biggest gains on turn 1, which has no history (turn+history 0.2670): `rw2+reason+hist` 0.3903 (+0.1234), fusion 0.4244 (+0.1575), reranker 0.5023 (+0.2354).

Sources: `final_dev_summary.md`, `final_fusion_dev_summary.md`, `rerank_dev_summary.md` and their `_table.csv` / `_by_turn.csv` files.

## Protocol

- Every choice was made on train (prompts, query variants, dense variant, fusion k and w, reranker alpha on a 700-turn train sample, BM25 k1/b); dev was run once per decision.
- Metric: nDCG@10 with pytrec_eval, top 100 per turn, averaged per domain, then over the 11 domains.
- Significance: two-sided paired randomization test vs turn+history over all 858 dev turns, 10,000 sign-flip permutations (seed 2027); the statistic is the macro-averaged difference.
- LLM: Claude Haiku 5.5 (`anthropic/claude-haiku-5-5`) via LiteLLM, `reasoning_effort=low`, `max_tokens=1024`, at $0.10 / $0.50 per million input / output tokens.
- Total LLM cost: **$3.7661**, the sum of `cost_usd` in the 8 `*_report.json` files: query rewrites and notes $0.5537 (as totalled in `final_dev_summary.md`), reranker dev $1.1955, reranker 700-turn train sample $0.8218, live re-run $1.1951, and $0 for the 220-turn sample (re-run from the cache, so its original cost is unrecorded). The $0.0037 of smoke tests in `final_dev_summary.md` is not in any report. BM25, dense and fusion make no LLM calls. The two fresh end-to-end re-runs add $1.3547 and $1.3593 (`fresh_reruns_dev.md`; they have no report files), so all recorded LLM usage is about **$6.48**.

## Reproduce

- BM25 `rw2+reason+hist`, fusion k1-w0.6 and `top5.jsonl`: the "How to regenerate" section of `final_fusion_dev_summary.md` (tested from a fresh clone).
- Reranker (dev 0.5217): "Reproduce the reranker result" in the main `README.md` (`run_rerank.py ... --reuse-scores`, no API key or cost).
- Final system for any split: `scripts/make_submission.py` (test-time mode verified on dev without labels; see `validation_report.md` and `SETUP.md` "Test-time run").

## Where to find what

- `<run>_train.csv`, `<run>_dev.csv`: per-domain nDCG@10 and macro for one run and split.
- `final_dev_*`: BM25 query variants on dev (table, significance, by turn, summary).
- `final_fusion_dev_*`: BM25 + dense fusion on dev, including "How to regenerate".
- `rerank_dev_*`, `rw2+reason+hist+rerank-v1_*`, `live-check_*`: LLM reranker results, train-sample grids and the live re-run.
- `fresh_reruns_dev.md`: the two fresh end-to-end re-runs of the final system on dev (scores, per-domain, by-turn, significance, cost); numbers only, the run files were not kept.
- `error_analysis_dev.csv`, `error_analysis_by_domain_dev.csv`: recall at 10/30/100, turns with no relevant passage in the top 30, and turns with nDCG@10 = 0 (overall and per domain) for the baseline, BM25, fusion and the final system on dev; made by `scripts/error_analysis.py` (the numbers in Section 5.5 of the paper).
- `rerank_scores/`: saved per-turn reranker scores (input for `--reuse-scores`).
- `fusion_grid_train.csv`: the RRF k/w grid on train (31 settings).
- `bm25-grid_*_train.csv`, `bm25-tuning*_dev_*`: BM25 k1/b tuning on train and its dev check.
- `*__dense-bge-small_*.csv`: dense runs.
- `rewrite-v1_*_report.json`, `reason-v1_*_report.json`, `*rerank*_report.json`: LLM usage and cost per run.
- `validation_report.md`: end-to-end pipeline validation (findings and fixes).
- `prompts/rewrite_v1.txt`, `prompts/reason_v1.txt`, `prompts/rerank_v1.txt`: the exact LLM prompts.

## Contributions (draft, team to confirm)

- **Rahul:** setup guide, data loader, LLM client, BM25 evaluation, query rewriting + notes, dense runs on Apple GPU, BM25+dense fusion, end-to-end validation, reranker overwrite guard.
- **Glen:** repo, baseline reproduction, Windows support, BM25 tuning, dense retrieval script, top-5 export.
- **Himanshu:** LLM reranker and its reproducibility (saved scores, `--reuse-scores`, live re-run).
