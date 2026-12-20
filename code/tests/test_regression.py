import csv
import json

import pytest

from agent import config
from agent.runner import run_case


def _expected_rows():
    with (config.DATASET_DIR / "sample_output.csv").open(encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


EXPECTED = _expected_rows()


@pytest.fixture(scope="module")
def rows(store, tmp_path_factory):
    trace_dir = tmp_path_factory.mktemp("traces")
    return {c: run_case(store, c, trace_dir) for c in sorted(store.sample_ids)}


def _allocations(cell):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(cell))


def _metrics(cell):
    return {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(cell)}


def _contains(expected, actual):
    """Every field the sample has must match. Extra fields in ours are allowed."""
    if isinstance(expected, dict):
        return all(k in actual and _contains(v, actual[k]) for k, v in expected.items())
    return expected == actual


def test_all_37_samples_present():
    assert len(EXPECTED) == 37


@pytest.mark.parametrize("case_id", sorted(EXPECTED))
def test_allocations_and_unallocated_match_sample(rows, case_id):
    got, want = rows[case_id], EXPECTED[case_id]
    assert _allocations(got["allocations_json"]) == _allocations(want["allocations_json"])
    assert float(got["unallocated_budget_usd"]) == float(want["unallocated_budget_usd"])


@pytest.mark.parametrize("case_id", sorted(EXPECTED))
def test_decision_metrics_match_sample(rows, case_id):
    got, want = _metrics(rows[case_id]["decision_metrics_json"]), _metrics(EXPECTED[case_id]["decision_metrics_json"])
    assert set(got) == set(want)
    for key, expected in want.items():
        assert _contains(expected, got[key]), key


def test_case_01_and_case_16_metric_values(rows):
    for case_id in ("case_01", "case_16"):
        got = _metrics(rows[case_id]["decision_metrics_json"])
        for key, expected in _metrics(EXPECTED[case_id]["decision_metrics_json"]).items():
            assert _contains(expected, got[key]), (case_id, key)
    pending = _metrics(rows["case_01"]["decision_metrics_json"])[("ad_12", "scope_29")]["secondary"]
    assert (pending["value"], pending["status"], pending["meets_limit"]) == (None, "pending", None)


# comparisons_json and creative_recommendations_json on the samples that have them -----------------
COMPARISON_SAMPLES = ["case_01", "case_30", "case_32", "case_33", "case_34", "case_636", "case_637"]


@pytest.mark.parametrize("case_id", COMPARISON_SAMPLES)
def test_comparison_ids_and_statuses_match_sample(rows, case_id):
    got = [(c["status"], c["comparison_id"]) for c in json.loads(rows[case_id]["comparisons_json"])]
    want = [(c["status"], c["comparison_id"]) for c in json.loads(EXPECTED[case_id]["comparisons_json"])]
    assert got == want


@pytest.mark.parametrize("case_id", COMPARISON_SAMPLES)
def test_creative_recommendation_ads_match_sample(rows, case_id):
    got = [c["ad_variant_id"] for c in json.loads(rows[case_id]["creative_recommendations_json"])]
    assert got == [c["ad_variant_id"] for c in json.loads(EXPECTED[case_id]["creative_recommendations_json"])]


@pytest.mark.parametrize("case_id", ["case_01", "case_34"])
def test_video_creative_reference_and_source_match_sample(rows, case_id):
    got = json.loads(rows[case_id]["creative_recommendations_json"])[0]
    want = json.loads(EXPECTED[case_id]["creative_recommendations_json"])[0]
    assert (got["reference"], got["source_id"]) == (want["reference"], want["source_id"])


@pytest.mark.parametrize("case_id", ["case_636", "case_637"])
def test_priced_test_costs_match_sample(rows, case_id):
    got = json.loads(rows[case_id]["comparisons_json"])[0]
    want = json.loads(EXPECTED[case_id]["comparisons_json"])[0]
    for key in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
        assert got[key] == want[key]


def test_case_01_analyzed_entry_carries_the_sample_numbers_and_varied_element(rows):
    analyzed = json.loads(rows["case_01"]["comparisons_json"])[0]
    assert analyzed["arms"] == ["arm_01", "arm_02"] and "video versus text only" in analyzed["varied"][0]
    for text in ("$6 each", "12.00%", "$9 each", "4.00%"):
        assert text in analyzed["finding"]


def test_samples_without_a_test_have_no_comparisons(rows):
    for case_id in ("case_16", "case_25"):
        assert json.loads(rows[case_id]["comparisons_json"]) == []
