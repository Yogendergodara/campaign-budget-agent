"""Writes evaluation/usage_report.md from a run's usage log and traces.

python code/evaluation/usage_report.py [--requests 500] [--usage code/cache/usage.jsonl] [--prices model=in:out,...]
Prices are USD per million tokens. Without them the report shows the free-tier cost only.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent


def read_usage(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_traces(traces_dir: Path, case_ids: list[str] | None = None) -> list[dict]:
    paths = sorted(traces_dir.glob("case_*.json"))
    traces = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    return [t for t in traces if case_ids is None or t["case_id"] in case_ids]


def parse_prices(text: str) -> dict[str, tuple[float, float]]:
    """'openai/gpt-oss-120b=0.15:0.60,openai/gpt-oss-20b=0.075:0.30' -> {model: (in, out)}"""
    prices = {}
    for part in filter(None, text.split(",")):
        model, pair = part.rsplit("=", 1)
        low, high = pair.split(":")
        prices[model] = (float(low), float(high))
    return prices


def _table(rows: list[list]) -> list[str]:
    head = ["Provider", "Model", "Calls", "Cache hits", "Input tokens", "Output tokens", "Total tokens"]
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def build_report(usage: list[dict], traces: list[dict], requests: int, prices: dict[str, tuple[float, float]]) -> str:
    models: dict[tuple[str, str], dict] = defaultdict(lambda: {"calls": 0, "hits": 0, "in": 0, "out": 0})
    for line in usage:
        m = models[(line["provider"], line["model"])]
        if line["cache_hit"]:
            m["hits"] += 1
        else:
            m["calls"] += 1
            m["in"] += line["input_tokens"]
            m["out"] += line["output_tokens"]
    calls = sum(m["calls"] for m in models.values())
    tokens_in, tokens_out = sum(m["in"] for m in models.values()), sum(m["out"] for m in models.values())
    purposes = Counter(line["purpose"] for line in usage if not line["cache_hit"])
    sources = Counter(t["narrative"]["source"] for t in traces)
    template = [t for t in traces if t["narrative"]["source"] == "template"]
    chosen = sources["template: chosen family"]
    late = sources["template: quota/deadline"]
    families: dict[str, Counter] = defaultdict(Counter)
    for t in traces:
        families[t.get("spec", {}).get("family", "unknown")][t["narrative"]["source"]] += 1
    skipped = sum(1 for t in traces if t["narrative"].get("media_skipped"))
    rows = [[p, m, v["calls"], v["hits"], f"{v['in']:,}", f"{v['out']:,}", f"{v['in'] + v['out']:,}"]
            for (p, m), v in sorted(models.items())]
    equivalent = {model: (v["in"] * prices[model][0] + v["out"] * prices[model][1]) / 1_000_000
                  for (_, model), v in models.items() if model in prices}
    lines = [
        "# Usage report", "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} from the usage log of the run that produced the submitted `output.csv` "
        f"({len({line['run_id'] for line in usage})} process(es): a run that is resumed after a quota or network stop "
        f"is several processes). Requests in the run: {requests}.", "",
        "## Models and tokens", "", *_table(rows),
        f"| **Total** | | **{calls}** | **{sum(m['hits'] for m in models.values())}** | **{tokens_in:,}** | **{tokens_out:,}** | **{tokens_in + tokens_out:,}** |",
        "", "A cache hit is a reply served from `code/cache/llm.sqlite`: it costs no tokens and is not counted as a call.", "",
        "## Per request", "",
        f"- Model calls per request: {calls / requests:.2f} ({', '.join(f'{n} {p}' for p, n in purposes.most_common())})",
        f"- Input tokens per request: {tokens_in / requests:,.0f}; output: {tokens_out / requests:,.0f}; total: "
        f"{(tokens_in + tokens_out) / requests:,.0f}", "",
        "## Cost", "",
        "- Estimated cost: **$0.00** (Groq free tier). Total and per request.",
    ]
    if equivalent:
        total = sum(equivalent.values())
        lines += [f"- Price-equivalent at paid prices ({', '.join(f'{m} {i}/{o} USD per M in/out' for m, (i, o) in prices.items())}): "
                  f"${total:.4f} in total, ${total / requests:.6f} per request."]
    else:
        lines += ["- Price-equivalent at paid prices: not computed (no price table was supplied; pass `--prices`)."]
    lines += ["", "## How the text was written", "",
              f"- Cases with LLM-written text: {sources['llm'] + sources['checkpoint']} of {len(traces)}",
              f"- Template, family chosen for the template: {chosen} (the free-tier token quota cannot cover an LLM call for every family "
              f"before the submission deadline, so these families keep the template text)",
              f"- Template, no accepted LLM answer before the quota/deadline cutoff (quota used up, or the reply failed the validator): {late}",
              f"- Template fallbacks (the LLM answer was rejected or unavailable): {len(template)}" + ("" if not template else " (" + "; ".join(
                  sorted({(t['narrative']['rejected'] or ['no reason recorded'])[0][:90] for t in template})) + ")"),
              f"- Cases still pending: {sources['pending']}",
              f"- Cases where a media description was skipped because no vision provider answered: {skipped}",
              f"- Vision (image) calls made: {purposes.get('media', 0)}", "",
              "## LLM versus template, per family", "",
              "| Family | Cases | LLM text | Template: chosen | Template: quota/deadline | Template: fallback |", "|---|---|---|---|---|---|"]
    for family, c in sorted(families.items()):
        lines.append(f"| {family} | {sum(c.values())} | {c['llm'] + c['checkpoint']} | {c['template: chosen family']} | "
                     f"{c['template: quota/deadline']} | {c['template']} |")
    lines += ["", "Allocations, metrics, evidence and the other columns come from the Python code in every case; the LLM only writes text.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=int, default=500, help="number of requests in the run (for the per-request averages)")
    parser.add_argument("--usage", type=Path, default=CODE_DIR / "cache" / "usage.jsonl")
    parser.add_argument("--traces", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--output", type=Path, default=CODE_DIR.parent / "output.csv",
                        help="the submitted CSV: only the traces of its cases are counted")
    parser.add_argument("--out", type=Path, default=CODE_DIR / "evaluation" / "usage_report.md")
    parser.add_argument("--prices", default="", help="model=in:out,... in USD per million tokens")
    args = parser.parse_args(argv)
    with args.output.open(encoding="utf-8", newline="") as f:
        case_ids = [row["case_id"] for row in csv.DictReader(f)]
    text = build_report(read_usage(args.usage), read_traces(args.traces, case_ids), args.requests, parse_prices(args.prices))
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
