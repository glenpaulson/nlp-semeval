# Environment setup and data download

Everything you need to run the RETECO sub-track 2a code on your machine. It takes about 15 minutes, mostly waiting for installs.

**You need:** Git, access to this repo, and a few GB of free disk space. Steps 1–6 are for **macOS** with [Homebrew](https://brew.sh). **On Windows, skip to [Windows setup](#windows-setup)**; Linux notes are at the end.

## 1. Clone the repo

```bash
git clone https://github.com/glenpaulson/nlp-semeval.git
cd nlp-semeval
```

Or in GitHub Desktop: **File → Clone repository**.

## 2. Install uv

```bash
brew install uv
```

## 3. Create the Python environment

```bash
uv sync
```

This creates `.venv/` with Python 3.12 and the exact package versions in `uv.lock`. uv downloads Python 3.12 itself if you don't have it. The first run takes a few minutes because Pyserini pulls in PyTorch.

## 4. Install Java 21

Pyserini runs the Lucene analyzer in Java. We need it to reproduce the official BM25 baseline exactly.

```bash
brew install openjdk@21
echo 'export JAVA_HOME="$(brew --prefix openjdk@21)/libexec/openjdk.jdk/Contents/Home"' >> ~/.zshrc
echo 'export JVM_PATH="$JAVA_HOME/lib/server/libjvm.dylib"' >> ~/.zshrc
source ~/.zshrc
```

## 5. Check the setup

```bash
uv run python -c "from pyserini.analysis import Analyzer, get_lucene_analyzer; print(Analyzer(get_lucene_analyzer()).analyze('Running drones'))"
```

You should see `['run', 'drone']`. That means Python, Pyserini and Java are connected.

## 6. Download the data (Track 2 only)

```bash
uv run hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset \
  --include "track2_recor/*" --include "split_manifest.json" \
  --local-dir reteco_data
```

- Repeat `--include` for each pattern. With one `--include` followed by two patterns, the second one is read as a file name.
- No login needed: the dataset is public. Official page: [DataScience-UIBK/RETECO-SemEval2027](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027).

You should end up with:

```text
reteco_data/
  split_manifest.json
  track2_recor/<domain>/
    documents.jsonl        corpus to search: {doc_id, content}
    benchmark_train.json   conversations: turns, query, conversation_history, gold_doc_ids
    benchmark_dev.json
    qrels_train.txt        relevance labels; topic id = <conv_id>_turn_<turn_id>
    qrels_dev.txt
```

There are 11 domains: biology, drones, earth_science, economics, hardware, law, medicalsciences, politics, psychology, robotics, sustainable_living. Across them: 496 train / 211 dev conversations and 2,113 train / 858 dev turns.

**Never commit `reteco_data/`.** It is in `.gitignore` because the files are too big for GitHub (100 MB limit per file), anything committed stays in git history forever, and everyone can download identical files with the command above.

## Test-time run (Jan 10)

The hidden test split has no qrels, so every script writes run and query files and skips scoring (it prints `no qrels for test: scoring skipped`). `scripts/make_submission.py` runs the final system end to end: rewrite-v1 and reason-v1 notes (LLM), `rw2+reason+hist` queries, BM25 top 100, LLM reranker (alpha=0.3) on the top 30, then writes and checks `submission/test/<domain>.trec`. It needs `ANTHROPIC_API_KEY`, `LLM_MODEL`, `JAVA_HOME` and `JVM_PATH` in `.env`.

1. Download the test data (re-run the command in step 6; add an `--include` pattern if the test files live elsewhere) and check that it loads:

   ```bash
   uv run python -c "from src.data import load_turns; print(len(load_turns('test')), 'test turns')"
   ```

2. Optional free rehearsal on dev without labels (reproduces dev 0.5217, no API calls). `--reuse-queries` keeps the committed rewrites and notes; without it the run stops at the first step, because the query files already exist:

   ```bash
   uv run python scripts/make_submission.py --split dev --no-eval --reuse-queries --reuse-scores
   ```

3. The test run (the dev rehearsal, with all LLM replies cached, takes about 1.5 minutes; the test run adds the LLM calls):

   ```bash
   caffeinate -i uv run python scripts/make_submission.py --split test
   ```

   `caffeinate -i` only keeps a Mac awake during the run. On Windows or Linux, leave it out and run `uv run python scripts/make_submission.py --split test`.

4. Check the files with the official checker (the loop is bash; on Windows run it in Git Bash):

   ```bash
   git clone --depth 1 https://github.com/DataScienceUIBK/RETECO.git ../RETECO
   for d in biology drones earth_science economics hardware law medicalsciences politics psychology robotics sustainable_living; do uv run python ../RETECO/starter_kit/format_checker.py submission/test/$d.trec --corpus reteco_data/track2_recor/$d/documents.jsonl --doc-key doc_id; done
   ```

5. Commit what the run produced, so the submission can be rebuilt for free: `queries/rewrite-v1/test/`, `queries/reason-v1/test/`, `results/rerank_scores/rw2+reason+hist+rerank-v1/test/`, `results/*_test_report.json` and `submission/test/`.

**Expected LLM cost: about $0.32** for ~200 test turns (estimate from the dev reports: $1.35 for 858 turns, of which the reranker is $1.20).

**Re-running is safe.** Completed LLM calls come from the cache at no cost, as long as you re-run on the same machine (the cache is local). Two steps stop on a re-run instead of replacing saved output:

- the query step (`run_rewrite.py`), because test query files already exist: add `--reuse-queries` if both rewrite and note files are complete for all 11 domains, or `--overwrite-queries` to finish a partial run;
- the reranker step, because test scores are already saved: add `--reuse-scores` (all domains finished) or `--overwrite-scores` (finish a partial run).

The overwrite flags only re-call the LLM for what isn't cached yet. Don't use them on a different machine: there the cache is empty, so every call is made again and gives different text.

**When the official test format is published, check:**

- where the test conversations are and what the file is called: update `TURNS_FILE` in `src/data.py` if it is not `<domain>/benchmark_test.json`;
- that test turns have the same fields (`turns`, `turn_id`, `query`, `conversation_history`, with `No previous conversation.` on turn 1) and that the corpus and doc IDs are unchanged;
- the submission layout: one file or one per domain, how topic IDs must look (they repeat across domains; see the TODO in `scripts/make_submission.py`), run ID rules (`RUN_ID`), run depth (`DEPTH`, now 100) and the column separator;
- how many runs a team may submit, and run the organisers' own checker on the final files.

## Daily use

- **Run a script:** `uv run python path/to/script.py`, or activate the environment once with `source .venv/bin/activate`.
- **After pulling teammates' changes:** run `uv sync` if `uv.lock` changed.
- **Add a package:** `uv add <package>`, then regenerate `requirements.txt`:
  ```bash
  uv export --format requirements-txt --no-hashes -o requirements.txt
  ```
  Commit `pyproject.toml`, `uv.lock` and `requirements.txt` together.
- **API keys:** put them in `.env` in the repo root. It is gitignored; never put keys in code.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `pytrec_eval` fails to build | Run `xcode-select --install`, then `uv sync` again. Still failing: `uv add pytrec-eval-terrier` (same `import pytrec_eval`). |
| Pyserini can't find the JVM | `echo $JAVA_HOME $JVM_PATH` must print real paths. Open a new terminal after editing `~/.zshrc`. |
| `unexpected argument '#'` when pasting commands | zsh doesn't treat `#` as a comment by default: `echo 'setopt interactive_comments' >> ~/.zshrc` |
| `hf: command not found` | Use `uv run hf ...`; `hf` is installed inside `.venv` with `huggingface_hub`. |

## Linux and Windows

- **Linux:** install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh` and Java with `sudo apt install openjdk-21-jdk`. Set `JVM_PATH=$JAVA_HOME/lib/server/libjvm.so`.
- **Windows:** the easiest route is WSL2 (Ubuntu), then follow the Linux steps.
