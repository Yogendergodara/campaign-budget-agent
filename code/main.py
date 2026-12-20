"""Entry point: python code/main.py [--cases case_01,case_02 | --sample] [--no-llm]"""
import argparse
import time

import openai
from pathlib import Path

from agent import config
from agent.llm import LLM, LLMError, list_models
from agent.output import write_csv
from agent.runner import run_cases
from agent.store import Store, load_store


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Allocate marketing budgets from dated evidence.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cases", type=lambda s: s.split(","), metavar="ID,ID",
                       help="comma-separated case ids to run (default: all scored cases)")
    group.add_argument("--sample", action="store_true", help="run the 37 sample cases")
    parser.add_argument("--no-llm", action="store_true", help="template text for every case, no model calls")
    parser.add_argument("--template-for", type=lambda s: frozenset(s.split(",")), default=frozenset(), metavar="FAMILY,FAMILY",
                        help="question families that use the template text instead of the LLM, e.g. ALLOCATE,CAPACITY")
    parser.add_argument("--finalize", action="store_true",
                        help="give the template text to every case that has no finished LLM answer yet, then write the CSV")
    parser.add_argument("--out", type=Path, help="write the CSV here instead of the default location")
    parser.add_argument("--traces", type=Path, help="write the case traces here instead of code/traces")
    parser.add_argument("--list-models", action="store_true",
                        help="print the model ids of every provider whose key is set, then exit")
    return parser


def select_cases(store: Store, cases: list[str] | None, sample: bool) -> list[str]:
    if cases:
        unknown = [c for c in cases if c not in store.requests]
        if unknown:
            raise SystemExit(f"unknown case ids: {', '.join(unknown)}")
        return cases
    return [c for c in store.requests if (c in store.sample_ids) == sample]


def output_path(cases: list[str] | None, sample: bool) -> Path:
    """Only a full scored run may write the root output.csv."""
    return config.DEBUG_OUTPUT_CSV if cases or sample else config.OUTPUT_CSV


def print_models() -> None:
    if not config.providers_with_a_key():
        raise SystemExit("no API key set: put GEMINI_LLM_API_KEY, GROQ_LLM_API_KEY or MINISTRAL_LLM_API_KEY in code/.env")
    for name in config.providers_with_a_key():
        try:
            print(f"{name}: " + ", ".join(list_models(name)))
        except openai.APIStatusError as exc:
            print(f"{name}: the provider rejected the request (HTTP {exc.status_code}). Check this provider's key.")


def print_usage(llm: LLM, seconds: float, cases: int) -> None:
    for row in llm.summary():
        print(f"{row['provider']}/{row['model']}: {row['calls']} calls, {row['cache_hits']} cache hits, "
              f"{row['input_tokens']} in / {row['output_tokens']} out tokens, ${row['cost_usd']:.2f}")
    for name, count in llm.rate_limited.items():
        print(f"{name}: {count} calls still rate limited (429) after the SDK retries, handed to the next provider")
    print(f"{seconds:.1f} s for {cases} cases ({seconds / max(cases, 1):.1f} s per case)")


def main() -> None:
    args = build_parser().parse_args()
    if args.list_models:
        print_models()
        return
    store = load_store(config.DATASET_DIR)
    selected = select_cases(store, args.cases, args.sample)
    try:
        llm = None if args.no_llm else LLM()
    except LLMError as exc:
        raise SystemExit(f"{exc}. Use --no-llm for the template text.")
    started = time.perf_counter()
    rows = run_cases(store, selected, llm, trace_dir=args.traces or config.TRACES_DIR, template_families=args.template_for,
                     finalize=args.finalize)
    pending = [c for c, row in zip(selected, rows) if row is None]
    if pending:
        if llm:
            print_usage(llm, time.perf_counter() - started, len(rows) - len(pending))
        raise SystemExit(f"{len(pending)} of {len(rows)} cases are pending: the LLM could not answer "
                         f"(a daily quota or the network). Nothing was written. Run the same command again later "
                         f"(finished cases are kept).")
    path = args.out or output_path(args.cases, args.sample)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, path)
    print(f"wrote {len(rows)} rows to {path}")
    if llm:
        print_usage(llm, time.perf_counter() - started, len(rows))

if __name__ == "__main__":
    main()
