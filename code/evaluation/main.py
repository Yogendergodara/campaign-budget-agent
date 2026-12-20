"""The evaluator: python code/evaluation/main.py [--csv output.csv] [--traces code/traces] [--out evaluation.md]

It re-computes from the raw rows (evaluation/recompute.py) and shares no engine code with the agent.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.store import Store, load_store  # noqa: E402  (the read-only loader is the only agent code used)
from evaluation.checks import l0_contract, l1_evidence, l2_recompute, l3_decision, l4_regression  # noqa: E402
from evaluation.checks.common import CaseCtx, CaseReport, Finding, build_index  # noqa: E402

LEVELS = (("L1", "evidence", l1_evidence), ("L2", "reasoning", l2_recompute), ("L3", "decision", l3_decision))


@dataclass
class Evaluation:
    reports: list[CaseReport]
    file_findings: list[Finding] = field(default_factory=list)


def scored_ids(store: Store) -> list[str]:
    return [c for c in store.requests if c not in store.sample_ids]


def _load_trace(traces_dir: Path | None, case_id: str) -> dict | None:
    path = None if traces_dir is None else traces_dir / f"{case_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None


def evaluate_csv(raw: bytes, store: Store, traces_dir: Path | None = None, case_ids: list[str] | None = None) -> Evaluation:
    ids = case_ids if case_ids is not None else scored_ids(store)
    rows, file_findings, per_case = l0_contract.read_file(raw, ids)
    index, reports = build_index(store), []
    for case_id in ids:
        report = CaseReport(case_id, list(per_case.get(case_id, [])))
        reports.append(report)
        row = rows.get(case_id)
        if row is None:
            continue
        findings, cells, note = l0_contract.check_row(row)
        report.findings += findings
        report.notes["L0"] = note
        if cells is None or any(f.severity == "FAIL" for f in findings):
            continue  # a broken row cannot be checked further
        ctx = CaseCtx(case_id, store.requests[case_id], store, index, row, cells, _load_trace(traces_dir, case_id))
        for level, _, module in LEVELS:
            findings, note = module.check(ctx)
            report.findings += findings
            report.notes[level] = note
        report.notes["steps"] = _steps(ctx.trace)
    return Evaluation(reports, file_findings)


def _steps(trace: dict | None) -> str:
    if trace is None:
        return "no trace file"
    narrative = trace.get("narrative", {}).get("source", "n/a")
    return f"trace: {len(trace['tool_calls'])} tool calls, {len(trace.get('llm_calls', []))} LLM calls, text from {narrative}"


# ---- evaluation.md ---------------------------------------------------------------------------
_TITLES = {"L0": "contract", "L1": "evidence", "L2": "reasoning", "L3": "decision"}


def _case_lines(report: CaseReport) -> list[str]:
    lines = [f"### {report.case_id} \u2014 {report.verdict}"]
    for level in ("L0", "L1", "L2", "L3"):
        mine = [f for f in report.findings if f.level == level]
        if mine:
            lines += [f"- {f.severity} [{f.level} {f.check}] {f.message}" for f in mine]
        elif level in report.notes:
            lines.append(f"- {level} {_TITLES[level]} \u2714 {report.notes[level]}")
        else:
            lines.append(f"- {level} {_TITLES[level]}: not run (the row is missing or unreadable)")
    if "steps" in report.notes:
        lines.append(f"- Steps: {report.notes['steps']}")
    return lines + [""]


def render(evaluation: Evaluation, regression: list | None, run_id: str) -> str:
    counts = Counter(r.verdict for r in evaluation.reports)
    by_check: dict[tuple, list] = {}
    for report in evaluation.reports:
        for f in report.findings:
            by_check.setdefault((f.level, f.check, f.severity), []).append(report.case_id)
    lines = ["# Evaluation report", "",
             f"Run: {run_id} \u00b7 Cases: {len(evaluation.reports)} \u00b7 PASS {counts['PASS']} \u00b7 WARN {counts['WARN']} \u00b7 FAIL {counts['FAIL']}",
             "", "## Summary by check", "", "| Level | Check | Severity | Cases | Example cases |", "|---|---|---|---|---|"]
    lines += [f"| {lv} | {chk} | {sev} | {len(ids)} | {', '.join(ids[:3])} |"
              for (lv, chk, sev), ids in sorted(by_check.items(), key=lambda kv: (kv[0][2] != "FAIL", -len(kv[1])))]
    if not by_check:
        lines.append("| - | none | - | 0 | - |")
    lines += [f"| L0 | file | {f.severity} | - | {f.message} |" for f in evaluation.file_findings]
    if regression is not None:
        passed = sum(r.passed for r in regression)
        lines += ["", "## L4 sample regression", "",
                  f"Allocations and unallocated exact: {sum(r.allocations_ok and r.unallocated_ok for r in regression)}/{len(regression)}"
                  f" \u00b7 decision metrics: {sum(r.metrics_ok for r in regression)}/{len(regression)}"
                  f" \u00b7 all three: {passed}/{len(regression)}"]
        lines += [f"- {r.case_id}: {r.detail}" for r in regression if not r.passed]
    lines += ["", "## Per-case verdicts", ""]
    for report in evaluation.reports:
        lines += _case_lines(report)
    return "\n".join(lines)


DEFAULT_CSV = REPO_ROOT / "output.csv"


def cases_in(raw: bytes, store: Store) -> list[str]:
    """The known case ids a partial CSV (a pilot or a debug run) contains, in file order."""
    text = raw.decode("utf-8", errors="replace")
    ids = [row.get("case_id", "") for row in csv.DictReader(io.StringIO(text, newline=""))]
    return [c for c in dict.fromkeys(ids) if c in store.requests]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent evaluator. The root output.csv must hold all 500 scored cases; "
                                                 "any other CSV is judged on the cases it contains.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--traces", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--out", type=Path, default=None, help="default: evaluation/evaluation.md for output.csv, "
                                                               "else cache/evaluation_<csv name>.md")
    parser.add_argument("--no-regression", action="store_true", help="skip L4 (it runs the agent on the 37 samples)")
    args = parser.parse_args(argv)
    store = load_store(REPO_ROOT / "dataset")
    raw = args.csv.read_bytes()
    full = args.csv.resolve() == DEFAULT_CSV.resolve()
    out = args.out or (CODE_DIR / "evaluation" / "evaluation.md" if full else CODE_DIR / "cache" / f"evaluation_{args.csv.stem}.md")
    evaluation = evaluate_csv(raw, store, args.traces, None if full else cases_in(raw, store))
    regression = None
    if not args.no_regression:
        produced = l4_regression.run_agent_on_samples(CODE_DIR)
        regression = l4_regression.compare(REPO_ROOT / "dataset" / "sample_output.csv", produced)
    text = render(evaluation, regression, datetime.now().strftime("%Y-%m-%d %H:%M"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    counts = Counter(r.verdict for r in evaluation.reports)
    print(f"{len(evaluation.reports)} cases: PASS {counts['PASS']} WARN {counts['WARN']} FAIL {counts['FAIL']} -> {out}")
    return 1 if counts["FAIL"] or any(f.severity == "FAIL" for f in evaluation.file_findings) else 0


if __name__ == "__main__":
    sys.exit(main())
