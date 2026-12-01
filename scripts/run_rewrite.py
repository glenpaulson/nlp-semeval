"""Run an LLM variant (rewrite or note) per turn; write queries/<variant>/<split>/<domain>.tsv and a JSON report."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data import DOMAINS, SPLITS, Turn, load_turns, scoring_skip_reason  # noqa: E402
from src.llm import LLMError, complete_many, resolve_model, usage_summary  # noqa: E402
from src.queries import validate_tsv, write_tsv  # noqa: E402
from src.rewrite import (  # noqa: E402
    build_messages,
    clean_note,
    clean_query,
    single_line,
    template_path,
    unsupported_terms,
    variant_kind,
)

PRICE_IN, PRICE_OUT = 0.10, 0.50  # USD per million input / output tokens
LLM_KWARGS = {"reasoning_effort": "low", "max_tokens": 1024}
TABLE_COLS = ["turns", "turn1_kept", "rewritten", "llm_calls", "cache_hits", "fallbacks", "flagged", "truncated"]
SUM_KEYS = TABLE_COLS + ["input_tokens", "output_tokens"]


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return round(input_tokens * PRICE_IN / 1e6 + output_tokens * PRICE_OUT / 1e6, 6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="rewrite-v1", help="prompts/<variant>.txt; reason-* variants produce notes")
    parser.add_argument("--split", default="dev", choices=SPLITS)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, help="default: all 11 domains")
    parser.add_argument("--limit", type=int, help="first N turns per domain; output goes to <split>-limit<N>/")
    parser.add_argument("--reuse-queries", action="store_true",
                        help="keep the existing query files: check them against the turns and stop, with no LLM calls and nothing written")
    parser.add_argument("--overwrite-queries", action="store_true",
                        help="replace existing query files (calls the LLM for anything not cached); without it the run stops first")
    parser.add_argument("--no-eval", action="store_true", help="accepted for a uniform pipeline; this script never scores")
    return parser.parse_args()


def rewrite_domain(turns: list[Turn], variant: str) -> tuple[list[str], dict]:
    """Return one text per turn (in order) and the domain's stats; "rewritten" counts turns whose text came from the LLM."""
    kind = variant_kind(variant)
    before = usage_summary()
    texts = [single_line(t.query) for t in turns]  # the original query is the fallback text
    to_send = [(i, m) for i, t in enumerate(turns) if (m := build_messages(t, variant)) is not None]
    outputs = complete_many([m for _, m in to_send], return_exceptions=True, **LLM_KWARGS)
    fallbacks: dict[str, str] = {}
    flagged: dict[str, list[str]] = {}
    truncated = 0
    for (i, _), output in zip(to_send, outputs):
        topic = turns[i].topic_id
        if isinstance(output, LLMError):
            fallbacks[topic] = f"LLMError: {output}"
            continue
        if isinstance(output, BaseException):
            raise output
        if kind == "note":
            cleaned, cut = clean_note(output)
            truncated += cut
        else:
            cleaned = clean_query(output)
        if not cleaned:
            fallbacks[topic] = f"empty after cleaning: {output!r}"
            continue
        texts[i] = cleaned
        if kind == "rewrite" and (terms := unsupported_terms(cleaned, turns[i])):
            flagged[topic] = terms
    after = usage_summary()
    stats = {
        "turns": len(turns),
        "turn1_kept": len(turns) - len(to_send),
        "rewritten": len(to_send) - len(fallbacks),
        "llm_calls": after["api_calls"] - before["api_calls"],
        "cache_hits": after["cache_hits"] - before["cache_hits"],
        "fallbacks": len(fallbacks),
        "flagged": len(flagged),
        "truncated": truncated,
        "input_tokens": after["input_tokens"] - before["input_tokens"],
        "output_tokens": after["output_tokens"] - before["output_tokens"],
        "fallback_reasons": fallbacks,
        "flagged_terms": flagged,
    }
    return texts, stats


def reuse_queries(out_dir: Path, domains: list[str], all_turns: list[Turn], limit: int | None) -> int:
    """Check the existing query files against the turns; no LLM calls, nothing is written."""
    failed = False
    for domain in domains:
        path = out_dir / f"{domain}.tsv"
        if not path.is_file():
            print(f"MISSING {path.relative_to(REPO_ROOT)}")
            failed = True
            continue
        turns = [t for t in all_turns if t.domain == domain][:limit]
        if problems := validate_tsv(path, turns):
            print(f"INVALID {path.relative_to(REPO_ROOT)}: {'; '.join(problems)}")
            failed = True
    print(f"reused {len(domains)} existing query files in {out_dir.relative_to(REPO_ROOT)}/ (no LLM calls, nothing written):",
          "FAILED" if failed else "all valid")
    return 1 if failed else 0


def main() -> int:
    args = parse_args()
    if not template_path(args.variant).is_file():
        sys.exit(f"no template for variant {args.variant!r}: expected {template_path(args.variant)}")
    kind = variant_kind(args.variant)
    domains = args.domains or list(DOMAINS)
    if skip := scoring_skip_reason(args.split, domains, args.no_eval):
        print(skip)
    split_dir = args.split if args.limit is None else f"{args.split}-limit{args.limit}"
    out_dir = REPO_ROOT / "queries" / args.variant / split_dir
    all_turns = load_turns(args.split, domains)
    if args.reuse_queries and args.overwrite_queries:
        sys.exit("--reuse-queries and --overwrite-queries cannot be combined")
    if args.reuse_queries:
        return reuse_queries(out_dir, domains, all_turns, args.limit)
    existing = [d for d in domains if (out_dir / f"{d}.tsv").is_file()]
    if existing and not args.overwrite_queries:  # stop before any LLM call: a rerun costs money and Haiku's text differs each time
        sys.exit(
            f"query files already exist in {out_dir.relative_to(REPO_ROOT)}/ ({len(existing)} of {len(domains)} domains) and this run "
            "would replace them with new LLM output, which costs money and can change committed results. "
            "Use --reuse-queries to keep them, or --overwrite-queries to replace them."
        )

    per_domain: dict[str, dict] = {}
    for domain in domains:
        turns = [t for t in all_turns if t.domain == domain][: args.limit]
        texts, stats = rewrite_domain(turns, args.variant)
        path = out_dir / f"{domain}.tsv"
        write_tsv(path, [(t.topic_id, text) for t, text in zip(turns, texts)])
        problems = validate_tsv(path, turns)
        if stats["llm_calls"] + stats["cache_hits"] != stats["turns"] - stats["turn1_kept"]:
            problems.append("LLM calls + cache hits != turns sent to the LLM")
        stats.update(
            valid=not problems,
            problems=problems,
            flagged_rate=round(stats["flagged"] / stats["rewritten"], 4) if stats["rewritten"] else 0.0,
            cost_usd=cost_usd(stats["input_tokens"], stats["output_tokens"]),
        )
        per_domain[domain] = stats

    totals = {k: sum(s[k] for s in per_domain.values()) for k in SUM_KEYS}
    totals.update(
        valid=all(s["valid"] for s in per_domain.values()),
        flagged_rate=round(totals["flagged"] / totals["rewritten"], 4) if totals["rewritten"] else 0.0,
        cost_usd=cost_usd(totals["input_tokens"], totals["output_tokens"]),
    )
    report = {
        "variant": args.variant,
        "kind": kind,
        "split": args.split,
        "limit": args.limit,
        "model": resolve_model(),
        "template": str(template_path(args.variant).relative_to(REPO_ROOT)),
        "llm_kwargs": LLM_KWARGS,
        "prices_usd_per_million_tokens": {"input": PRICE_IN, "output": PRICE_OUT},
        "note": "tokens and cost count API calls made in this run; cache hits cost nothing",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "domains": per_domain,
        "totals": totals,
    }
    report_path = REPO_ROOT / "results" / f"{args.variant}_{split_dir}_report.json"
    keep_report = totals["llm_calls"] == 0 and report_path.is_file()  # all from cache: keep the cost report of the run that paid
    if keep_report:
        print(f"no API calls (all cached): kept the existing cost report {report_path.relative_to(REPO_ROOT)}")
    else:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rule = "-" * (20 + 11 * len(TABLE_COLS) + 8)
    print(f"\n{'domain':<20}" + "".join(f"{c:>11}" for c in TABLE_COLS) + f"{'valid':>8}")
    print(rule)
    for domain, s in per_domain.items():
        print(f"{domain:<20}" + "".join(f"{s[c]:>11,}" for c in TABLE_COLS) + f"{'OK' if s['valid'] else 'FAIL':>8}")
    print(rule)
    print(f"{'TOTAL':<20}" + "".join(f"{totals[c]:>11,}" for c in TABLE_COLS) + f"{'OK' if totals['valid'] else 'FAIL':>8}")

    for domain, s in per_domain.items():
        for topic_id, reason in s["fallback_reasons"].items():
            print(f"fallback {domain}/{topic_id}: {reason}")
        if args.limit is not None:
            for topic_id, terms in s["flagged_terms"].items():
                print(f"flagged {domain}/{topic_id}: {', '.join(terms)}")
        for problem in s["problems"]:
            print(f"INVALID {domain}: {problem}")

    if kind == "rewrite":
        print(f"\nflagged rate: {totals['flagged']}/{totals['rewritten']} rewritten turns = {totals['flagged_rate']:.1%}")
    print("usage_summary():", usage_summary())
    print(f"estimated cost: ${totals['cost_usd']:.4f} (at ${PRICE_IN:.2f} / ${PRICE_OUT:.2f} per million input / output tokens)")
    report_note = "kept the existing report" if keep_report else f"wrote {report_path.relative_to(REPO_ROOT)}"
    print(f"wrote {len(per_domain)} files to {out_dir.relative_to(REPO_ROOT)}/; {report_note}")
    print("validation:", "all domains passed" if totals["valid"] else "FAILED (see INVALID lines)")
    return 0 if totals["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
