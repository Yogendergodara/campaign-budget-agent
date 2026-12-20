"""L4: run the agent on the 37 samples (through its command line) and compare with the worked plans."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_TOL = 0.01


@dataclass(frozen=True)
class SampleResult:
    case_id: str
    allocations_ok: bool
    unallocated_ok: bool
    metrics_ok: bool
    detail: str

    @property
    def passed(self) -> bool:
        return self.allocations_ok and self.unallocated_ok and self.metrics_ok


def run_agent_on_samples(code_dir: Path) -> Path:
    """python code/main.py --sample --no-llm, writing into code/cache/regression/ so no run artifact is overwritten."""
    work = code_dir / "cache" / "regression"
    out = work / "sample_output.csv"
    subprocess.run([sys.executable, str(code_dir / "main.py"), "--sample", "--no-llm", "--out", str(out),
                    "--traces", str(work / "traces")], check=True, capture_output=True, cwd=code_dir.parent)
    return out


def _rows(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def _allocations(cell: str) -> list[tuple]:
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(a["allocation_usd"], 2)) for a in json.loads(cell))


def _contains(expected, actual) -> bool:
    """Every field of the worked plan must match. Extra fields in ours are allowed."""
    if isinstance(expected, dict):
        return all(k in actual and _contains(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, (int, float)) and not isinstance(expected, bool) and isinstance(actual, (int, float)):
        return abs(expected - actual) <= _TOL
    return expected == actual


def _metrics_match(want: str, got: str) -> bool:
    key = lambda cell: {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(cell)}  # noqa: E731
    w, g = key(want), key(got)
    return set(w) == set(g) and all(_contains(w[k], g[k]) for k in w)


def compare(expected_path: Path, produced_path: Path) -> list[SampleResult]:
    expected, produced = _rows(expected_path), _rows(produced_path)
    results = []
    for case_id, want in expected.items():
        got = produced.get(case_id)
        if got is None:
            results.append(SampleResult(case_id, False, False, False, "the agent wrote no row"))
            continue
        alloc = _allocations(got["allocations_json"]) == _allocations(want["allocations_json"])
        unalloc = abs(float(got["unallocated_budget_usd"]) - float(want["unallocated_budget_usd"])) <= _TOL
        metrics = _metrics_match(want["decision_metrics_json"], got["decision_metrics_json"])
        detail = "" if alloc and unalloc and metrics else (
            f"allocations {_allocations(got['allocations_json'])} vs {_allocations(want['allocations_json'])}; "
            f"unallocated {got['unallocated_budget_usd']} vs {want['unallocated_budget_usd']}")
        results.append(SampleResult(case_id, alloc, unalloc, metrics, detail))
    return results
