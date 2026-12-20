import csv
import json

import pytest

from agent.output import COLUMNS, validate_row, write_csv
from agent.runner import run_case


@pytest.fixture(scope="module")
def good(store, tmp_path_factory):
    return run_case(store, "case_01", tmp_path_factory.mktemp("t"))


def mutated(row, **changes):
    return {**row, **changes}


def test_good_row_is_valid(store, good):
    assert validate_row(good, store.requests["case_01"].budget_usd) == []


def test_header_and_json_cells_are_checked(store, good):
    budget = 180.0
    assert validate_row({k: good[k] for k in reversed(COLUMNS)}, budget)
    assert validate_row(mutated(good, comparisons_json="{not json"), budget)
    assert validate_row(mutated(good, comparisons_json="{}"), budget)


def test_money_must_add_up_to_budget(good):
    assert validate_row(mutated(good, unallocated_budget_usd="14"), 180.0)


def test_pending_value_must_be_null_and_values_rounded(good):
    metrics = json.loads(good["decision_metrics_json"])
    pending = next(m for m in metrics if m["secondary"]["status"] == "pending")
    pending["secondary"]["value"] = 0
    assert validate_row(mutated(good, decision_metrics_json=json.dumps(metrics)), 180.0)
    metrics = json.loads(good["decision_metrics_json"])
    metrics[0]["primary"]["value"] = 6.123
    assert validate_row(mutated(good, decision_metrics_json=json.dumps(metrics)), 180.0)


def test_null_vs_zero_in_real_output(good):
    pending = next(m for m in json.loads(good["decision_metrics_json"]) if m["secondary"]["status"] == "pending")
    assert pending["secondary"]["value"] is None and pending["secondary"]["meets_limit"] is None


def test_unallocated_excludes_nothing_but_allocations(good):
    allocated = sum(a["allocation_usd"] for a in json.loads(good["allocations_json"]))
    assert allocated == 165 and good["unallocated_budget_usd"] == "15"


def test_write_csv_is_compact_lf_and_round_trips(good, tmp_path):
    path = tmp_path / "out.csv"
    write_csv([good], path)
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.startswith(",".join(COLUMNS).encode())
    with path.open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == [good]
    assert ": " not in good["allocations_json"] and ", " not in good["allocations_json"]


def test_run_case_writes_a_trace(store, tmp_path):
    run_case(store, "case_16", tmp_path)
    trace = json.loads((tmp_path / "case_16.json").read_text(encoding="utf-8"))
    assert {"tool_calls", "candidates", "caps", "allocation_steps", "output_row"} <= set(trace)
    assert {c["tool"] for c in trace["tool_calls"]} >= {"get_case_scopes", "get_outcomes", "get_ad_limits"}
    assert [s["amount"] for s in trace["allocation_steps"]] == [30, 89, 45]
    assert trace["validation_problems"] == []


def test_evidence_refs_are_unique_and_used(good):
    ids = [e["source_id"] for e in json.loads(good["evidence_refs_json"])]
    assert len(ids) == len(set(ids)) and ids[0] == "case_01"
    assert {"scope_29", "ad-limit_01", "secondary-report_04"} <= set(ids)
    assert "secondary-report_05" not in ids


def test_projected_value_is_a_number_and_unavailable_is_null(good):
    metrics = json.loads(good["decision_metrics_json"])
    metrics[0]["primary"].update(status="projected", value=11.0)
    assert validate_row(mutated(good, decision_metrics_json=json.dumps(metrics)), 180.0) == []
    metrics[0]["primary"].update(status="unavailable", value=11.0)
    assert validate_row(mutated(good, decision_metrics_json=json.dumps(metrics)), 180.0)


def test_comparison_and_creative_cells_are_validated(store, tmp_path):
    row = run_case(store, "case_01", tmp_path)
    assert validate_row(row, 180.0) == []
    comps = json.loads(row["comparisons_json"])
    comps[0]["comparison_id"] = None  # an analyzed entry needs its id
    assert validate_row(mutated(row, comparisons_json=json.dumps(comps)), 180.0)
    comps = json.loads(row["comparisons_json"])
    comps[1]["status"] = "done"
    assert validate_row(mutated(row, comparisons_json=json.dumps(comps)), 180.0)
    comps = json.loads(row["comparisons_json"])
    comps[0]["arms"] = "arm_01"
    assert validate_row(mutated(row, comparisons_json=json.dumps(comps)), 180.0)
    creative = json.loads(row["creative_recommendations_json"])
    creative[0]["proposed_change"] = ""
    assert validate_row(mutated(row, creative_recommendations_json=json.dumps(creative)), 180.0)
