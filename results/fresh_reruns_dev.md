# Fresh end-to-end re-runs of the final system (dev)

Two runs of the whole final system on dev, made to measure how much the LLM steps change the score. The committed result (0.5217) is unchanged and still rebuilds from the saved scores; these runs are a measurement, not a replacement.

**These numbers were copied from the console output of the runs. The run files (queries, per-turn scores, run files and the comparison tables) were not kept, so these two runs cannot be rebuilt.** Only the Dec 3 run has full tables; for the Dec 1 run only the macro scores, cost and counts were recorded.

## Setup

- Command: `make_submission.py --split dev --overwrite-queries --overwrite-scores` on a clean checkout of `main` (commit `8820a07` for both runs), with an **empty LLM cache**, so every step called the API: rewrite-v1, reason-v1 and the reranker.
- Fixed settings, nothing re-tuned: query variant `rw2+reason+hist`, BM25 k1=0.9 b=0.4, reranker top 30 with alpha=0.3, Claude Haiku 5.5 (`reasoning_effort=low`, `max_tokens=1024`).
- Both runs exited cleanly and the submission format check passed (858 turns, 100 unique corpus docs per turn, ranks 1-100, 6 columns). Dev scores are nDCG@10 from pytrec_eval, computed by `eval_queries.py`, `run_rerank.py` and `compare_runs.py`.
- The Dec 3 run also rebuilt the official baseline `baseline-turn-history` (0.4379, as before) for the comparison.

## Dev macro nDCG@10 for all runs of the final system

| run | BM25 stage (`rw2+reason+hist`) | after rerank | vs `baseline-turn-history` (0.4379) |
| --- | ---: | ---: | ---: |
| saved run (committed, rebuilds with `--reuse-scores`) | 0.4779 | **0.5217** | +0.0838 |
| reranker re-run only, on the saved queries (`live-check_dev.csv`) | 0.4779 | 0.5200 | +0.0821 |
| fresh run 1 (Dec 1) | 0.4799 | 0.5132 | +0.0753 |
| fresh run 2 (Dec 3) | 0.4801 | 0.5142 | +0.0764 (p = 0.0001) |

The full pipeline moves by up to about 0.009 between runs (0.5132 to 0.5217); the saved run is the highest. The BM25 stage is nearly the same in every run (0.4779 to 0.4801), so the difference comes from the LLM rewrites, notes and reranker scores. Every run beats the baseline by more than +0.075.

## LLM calls and cost

| | rewrite-v1 | reason-v1 | reranker | total |
| --- | ---: | ---: | ---: | ---: |
| calls (both runs) | 647 | 858 | 858 | 2,363 |
| fresh run 1, cost | $0.0529 | $0.1063 | $1.1955 | $1.3547 |
| fresh run 2, cost | $0.0532 | $0.1064 | $1.1997 | $1.3593 |

Cache hits were 0 in both runs. Rewrites flagged by the unsupported-terms check: 38 of 647 (5.9%) in run 1, 41 of 647 (6.3%) in run 2. Reranker replies with no usable scores: 0 in both runs; replies with fewer than 30 scores: 0 in run 1, 1 in run 2 (that turn keeps BM25 order for the unscored passages).

## Fresh run 2 (Dec 3): dev nDCG@10 per domain

| domain | baseline-turn-history | rw2+reason+hist | rw2+reason+hist + rerank (alpha 0.3) |
| --- | ---: | ---: | ---: |
| biology | 0.6065 | 0.7417 | 0.7396 |
| drones | 0.2954 | 0.2567 | 0.2855 |
| earth_science | 0.6264 | 0.7042 | 0.6358 |
| economics | 0.4740 | 0.5259 | 0.6129 |
| hardware | 0.3378 | 0.3197 | 0.3884 |
| law | 0.3437 | 0.3793 | 0.4110 |
| medicalsciences | 0.1730 | 0.1785 | 0.2492 |
| politics | 0.3219 | 0.3130 | 0.3538 |
| psychology | 0.5726 | 0.6595 | 0.6886 |
| robotics | 0.5123 | 0.5961 | 0.6169 |
| sustainable_living | 0.5531 | 0.6064 | 0.6748 |
| **macro (11)** | **0.4379** | **0.4801** | **0.5142** |

## Fresh run 2: paired randomization test vs `baseline-turn-history`

Two-sided, 858 dev turns, 10,000 sign-flip permutations (seed 2027), macro-weighted; p = 0.0001 is the smallest value possible (read it as p ≤ 0.0001).

| run | dev macro | delta | p-value | turns better / same / worse |
| --- | ---: | ---: | ---: | ---: |
| `rw2+reason+hist` | 0.4801 | +0.0422 | 0.0001 | 276 / 404 / 178 |
| `rw2+reason+hist` + rerank (alpha 0.3) | 0.5142 | +0.0764 | 0.0001 | 357 / 267 / 234 |

## Fresh run 2: by turn number (turns pooled over all domains)

| turn | turns | `baseline-turn-history` | + rerank | delta | better / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 211 | 0.2670 | 0.4968 | +0.2298 | 116 / 32 |
| T2 | 211 | 0.5466 | 0.5777 | +0.0311 | 77 / 70 |
| T3 | 211 | 0.5568 | 0.5778 | +0.0210 | 76 / 72 |
| T4 | 121 | 0.5632 | 0.6099 | +0.0468 | 50 / 34 |
| T5+ | 104 | 0.5716 | 0.6276 | +0.0560 | 38 / 26 |

The pattern matches the saved run: the biggest gain is on turn 1, and the reranker loses on earth_science (0.7042 to 0.6358 here, 0.6990 to 0.6581 in the saved run).
