"""Mutation tests: a good plan passes, and each kind of damage is caught by the evaluator."""
import copy
import csv
import io
import json
import shutil

import pytest

from agent.runner import run_case
from evaluation.checks import l0_contract, l4_regression
from evaluation.main import evaluate_csv, render

IDS = ["case_01", "case_36", "case_37", "case_52", "case_54", "case_62", "case_82", "case_126", "case_127", "case_433"]


@pytest.fixture(scope="module")
def good(store, tmp_path_factory):
    traces = tmp_path_factory.mktemp("traces")
    rows = [run_case(store, c, traces) for c in IDS]
    return rows, traces


def to_raw(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=l0_contract.COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def mutate(rows, case_id, edit):
    """A copy of the rows where `edit(cells, row)` has changed one case. Cells are re-serialized compactly."""
    rows = copy.deepcopy(rows)
    row = next(r for r in rows if r["case_id"] == case_id)
    cells = {c: json.loads(row[c]) for c in l0_contract.JSON_COLUMNS}
    edit(cells, row)
    for column, value in cells.items():
        row[column] = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return rows


def run(store, good, rows=None, raw=None, traces="default", ids=IDS):
    rows_, traces_dir = good
    return evaluate_csv(raw if raw is not None else to_raw(rows if rows is not None else rows_), store,
                        traces_dir if traces == "default" else traces, ids)


def failed(evaluation, case_id=None):
    return {(f.level, f.check) for r in evaluation.reports if case_id in (None, r.case_id)
            for f in r.findings if f.severity == "FAIL"} | \
           {(f.level, f.check) for f in evaluation.file_findings if f.severity == "FAIL"}


def test_good_rows_pass_every_level(store, good):
    evaluation = run(store, good)
    assert [r.verdict for r in evaluation.reports] == ["PASS"] * len(IDS)
    assert all({"L0", "L1", "L2", "L3"} <= set(r.notes) for r in evaluation.reports)


# --- the five mutations the task names -----------------------------------------------------------
def test_a_broken_cap_fails(store, good):
    def over_cap(cells, row):
        cells["allocations_json"][0]["allocation_usd"] += 10
        row["unallocated_budget_usd"] = str(float(row["unallocated_budget_usd"]) - 10).rstrip("0").rstrip(".")
    assert failed(run(store, good, mutate(good[0], "case_62", over_cap)), "case_62") & {("L3", "ad limit"), ("L3", "scope cap")}


def test_a_future_report_fails(store, good):
    req = store.requests["case_01"]
    future = next(r for v in store.secondary_by_delivery.values() for r in v
                  if r.reported_on > req.as_of and store.scope[store.delivery[r.delivery_id].scope_id].case_id == "case_01")
    def leak(cells, row):
        cells["evidence_refs_json"].append({"source_id": future.report_id, "detail": "settled later"})
    assert ("L1", "future evidence") in failed(run(store, good, mutate(good[0], "case_01", leak)), "case_01")


def test_a_limit_row_that_is_not_effective_yet_fails(store, good):
    req = store.requests["case_62"]
    row = next(x for v in store.limits_by_scope_ad.values() for x in v if x.effective_on > req.as_of
               and store.scope[x.scope_id].case_id == "case_62")
    def leak(cells, r):
        cells["evidence_refs_json"].append({"source_id": row.limit_id, "detail": "next release"})
    assert ("L1", "future evidence") in failed(run(store, good, mutate(good[0], "case_62", leak)), "case_62")


def test_flipping_null_and_zero_fails(store, good):
    def pending_to_zero(cells, row):
        m = next(m for m in cells["decision_metrics_json"] if m["secondary"]["status"] == "pending")
        m["secondary"]["value"] = 0
    def confirmed_to_null(cells, row):
        cells["decision_metrics_json"][0]["primary"]["value"] = None
    assert ("L0", "null vs 0") in failed(run(store, good, mutate(good[0], "case_01", pending_to_zero)), "case_01")
    assert ("L0", "null vs 0") in failed(run(store, good, mutate(good[0], "case_36", confirmed_to_null)), "case_36")


def test_a_dropped_case_row_fails(store, good):
    rows = [r for r in good[0] if r["case_id"] != "case_36"]
    evaluation = run(store, good, rows)
    assert ("L0", "case coverage") in failed(evaluation, "case_36")
    assert [r.verdict for r in evaluation.reports if r.case_id == "case_36"] == ["FAIL"]
    assert not failed(evaluation, "case_62")  # the other cases are still judged on their own


def test_a_wrong_cost_per_outcome_fails(store, good):
    def wrong(cells, row):
        cells["decision_metrics_json"][0]["primary"]["value"] += 1
    assert ("L2", "primary value") in failed(run(store, good, mutate(good[0], "case_01", wrong)), "case_01")


# --- more damage, one check each -----------------------------------------------------------------
def test_a_wrong_secondary_rate_or_limit_verdict_fails(store, good):
    def wrong_rate(cells, row):
        cells["decision_metrics_json"][0]["secondary"]["value"] += 1
    def wrong_verdict(cells, row):
        m = cells["decision_metrics_json"][0]["secondary"]
        m["meets_limit"] = not m["meets_limit"]
    assert ("L2", "secondary value") in failed(run(store, good, mutate(good[0], "case_01", wrong_rate)), "case_01")
    assert ("L2", "limit check") in failed(run(store, good, mutate(good[0], "case_01", wrong_verdict)), "case_01")


def test_a_missing_or_invented_metric_pair_fails(store, good):
    drop = mutate(good[0], "case_54", lambda cells, row: cells["decision_metrics_json"].pop())
    ineligible = next(s.scope_id for s in store.scopes_by_case["case_54"] if s.eligible != 1)
    def invent(cells, row):
        cells["decision_metrics_json"][0]["scope"]["scope_id"] = ineligible
    assert ("L2", "coverage") in failed(run(store, good, drop), "case_54")
    assert ("L2", "coverage") in failed(run(store, good, mutate(good[0], "case_54", invent)), "case_54")


def test_budget_must_balance(store, good):
    assert ("L3", "budget") in failed(run(store, good, mutate(good[0], "case_62", lambda c, row: row.update(unallocated_budget_usd="1"))), "case_62")


def test_funding_an_ineligible_scope_or_a_failing_secondary_fails(store, good):
    ineligible = next(s.scope_id for s in store.scopes_by_case["case_54"] if s.eligible != 1)
    def to_ineligible(cells, row):
        cells["allocations_json"][0]["scope"]["scope_id"] = ineligible
    assert ("L3", "eligibility") in failed(run(store, good, mutate(good[0], "case_54", to_ineligible)), "case_54")
    def fund_the_failure(cells, row):  # ad_13 in scope_110 has 12% uninstalls against a 10% limit
        cells["allocations_json"] = [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 70}]
        row["unallocated_budget_usd"] = "110"
    assert ("L3", "secondary") in failed(run(store, good, mutate(good[0], "case_01", fund_the_failure)), "case_01")


def test_a_future_ad_limit_must_not_set_the_cap(store, good):
    """case_62: ad_135's newest visible limit is $0. Using the older $125 row (or the future one) is a FAIL."""
    def use_old_limit(cells, row):
        cells["allocations_json"] = [{"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_674"}, "allocation_usd": 20}]
        row["unallocated_budget_usd"] = "105"
    assert ("L3", "ad limit") in failed(run(store, good, mutate(good[0], "case_62", use_old_limit)), "case_62")


def test_the_shared_cap_and_single_block_rules_are_enforced(store, good):
    def over_shared(cells, row):
        cells["allocations_json"][0]["allocation_usd"] += 30
        cells["allocations_json"][1]["allocation_usd"] += 30
        row["unallocated_budget_usd"] = "0"
    assert ("L3", "shared cap") in failed(run(store, good, mutate(good[0], "case_82", over_shared)), "case_82")
    def two_blocks(cells, row):
        cells["allocations_json"].append({"ad_variant_id": "ad_42", "scope": {"scope_id": "scope_336"}, "allocation_usd": 5})
        row["unallocated_budget_usd"] = "5"
    assert ("L3", "single block") in failed(run(store, good, mutate(good[0], "case_54", two_blocks)), "case_54")
    def partial_block(cells, row):
        cells["allocations_json"][0]["allocation_usd"] -= 10
        row["unallocated_budget_usd"] = str(float(row["unallocated_budget_usd"]) + 10).rstrip("0").rstrip(".")
    assert ("L3", "single block") in failed(run(store, good, mutate(good[0], "case_54", partial_block)), "case_54")


def test_a_priced_test_must_be_consistent(store, good):
    def lie(cells, row):
        c = cells["comparisons_json"][-1]
        c["fits_budget"] = not c["fits_budget"]
    def wrong_cost(cells, row):
        cells["comparisons_json"][-1]["estimated_cost_usd"] += 7
        cells["comparisons_json"][-1]["fits_budget"] = True
    base = next(r for r in good[0] if r["case_id"] == "case_433")
    assert "fits_budget" in base["comparisons_json"]
    assert ("L3", "test cost") in failed(run(store, good, mutate(good[0], "case_433", lie)), "case_433")
    assert ("L3", "test cost") in failed(run(store, good, mutate(good[0], "case_433", wrong_cost)), "case_433")
    def invent_deadline(cells, row):
        cells["comparisons_json"][-1]["fits_deadline"] = False
        cells["comparisons_json"][-1].pop("result_date", None)
    assert ("L3", "test deadline") in failed(run(store, good, mutate(good[0], "case_433", invent_deadline)), "case_433")


def test_crediting_a_change_that_is_not_isolated_fails(store, good):
    def credit(cells, row):
        cells["comparisons_json"][0]["finding"] += " The first-sentence edit can be credited for the lift."
    # case_127 changed the video window and the CTA: two things, so crediting either is a FAIL
    assert ("L2", "credit") in failed(run(store, good, mutate(good[0], "case_127", credit)), "case_127")
    # case_126 changed one thing (the played window), so the same sentence is allowed there
    assert ("L2", "credit") not in failed(run(store, good, mutate(good[0], "case_126", credit)), "case_126")
    def negated(cells, row):
        cells["comparisons_json"][0]["finding"] += " Nothing can be credited to a single change."
    assert ("L2", "credit") not in failed(run(store, good, mutate(good[0], "case_127", negated)), "case_127")


def test_invented_numbers_and_ids_in_text_fail(store, good):
    def invent(cells, row):
        row["rationale"] += " It lifted conversions by 37.42% in ad_9999."
    evaluation = run(store, good, mutate(good[0], "case_36", invent))
    assert ("L2", "text numbers") in failed(evaluation, "case_36")


def test_creative_references_must_exist(store, good):
    def bad_reference(cells, row):
        cells["creative_recommendations_json"][0]["reference"] = "00:99\u201301:00"
    case = next(r["case_id"] for r in good[0] if any(c.get("source_id", "").startswith("video-segment_")
                for c in json.loads(r["creative_recommendations_json"])))
    assert ("L2", "creative reference") in failed(run(store, good, mutate(good[0], case, bad_reference)), case)


def test_citing_a_record_of_another_case_or_a_missing_id_fails(store, good):
    other = next(s.scope_id for s in store.scope.values() if s.case_id and s.case_id != "case_62")
    def foreign(cells, row):
        cells["evidence_refs_json"] += [{"source_id": other, "detail": "x"}, {"source_id": "delivery_99999", "detail": "x"},
                                        {"source_id": "case_01", "detail": "x"}]
    result = failed(run(store, good, mutate(good[0], "case_62", foreign)), "case_62")
    assert {("L1", "other case"), ("L1", "missing id")} <= result


def test_the_trace_must_show_the_retrieval(store, good, tmp_path):
    rows, traces = good
    for name in ("case_62.json",):
        trace = json.loads((traces / name).read_text(encoding="utf-8"))
        trace["tool_calls"] = [c for c in trace["tool_calls"] if c["tool"] != "get_secondary"]
        (tmp_path / name).write_text(json.dumps(trace), encoding="utf-8")
    shutil.copy(traces / "case_36.json", tmp_path / "case_36.json")
    evaluation = evaluate_csv(to_raw(rows), store, tmp_path, ["case_62", "case_36", "case_01"])
    assert ("L1", "retrieval") in failed(evaluation, "case_62")
    missing = next(r for r in evaluation.reports if r.case_id == "case_01")
    assert missing.verdict == "WARN" and missing.findings[0].check == "trace"


def test_a_trace_that_looked_up_the_wrong_event_fails(store, good, tmp_path):
    trace = json.loads((good[1] / "case_62.json").read_text(encoding="utf-8"))
    next(c for c in trace["tool_calls"] if c["tool"] == "get_outcomes")["args"]["event"] = "outbound_click"
    (tmp_path / "case_62.json").write_text(json.dumps(trace), encoding="utf-8")
    assert ("L1", "wrong metric") in failed(evaluate_csv(to_raw(good[0]), store, tmp_path, IDS), "case_62")


# --- contract damage --------------------------------------------------------------------------------
@pytest.mark.parametrize("damage, expected", [
    (lambda raw: raw.replace(b"unallocated_budget_usd", b"unallocated"), ("L0", "header")),
    (lambda raw: raw.replace(b"\n", b"\r\n"), ("L0", "line endings")),
    (lambda raw: raw + b"case_999,[],0,[],[],[],[],extra row\n", ("L0", "case coverage")),
])
def test_file_level_damage_is_caught(store, good, damage, expected):
    assert expected in failed(run(store, good, raw=damage(to_raw(good[0]))))


def test_json_cell_damage_is_caught(store, good):
    def broken(rows, edit):
        rows = copy.deepcopy(rows)
        edit(rows[0])
        return rows
    for edit, check in [(lambda r: r.update(allocations_json="[{"), "json"),
                        (lambda r: r.update(comparisons_json='[{"status":"done"}]'), "fields"),
                        (lambda r: r.update(allocations_json=r["allocations_json"].replace(":", ": ")), "json"),
                        (lambda r: r.update(unallocated_budget_usd="abc"), "fields"),
                        (lambda r: r.update(rationale=" "), "fields")]:
        assert ("L0", check) in failed(run(store, good, broken(good[0], edit)), IDS[0])


def test_unrounded_values_fail(store, good):
    def unrounded(cells, row):
        cells["decision_metrics_json"][0]["primary"]["value"] = 6.123
    assert ("L0", "rounding") in failed(run(store, good, mutate(good[0], "case_01", unrounded)), "case_01")


# --- L4 and the report ---------------------------------------------------------------------------------
def test_the_sample_regression_report_compares_allocations_exactly(tmp_path):
    from agent import config
    results = l4_regression.compare(config.DATASET_DIR / "sample_output.csv", config.DATASET_DIR / "sample_output.csv")
    assert len(results) == 37 and all(r.passed for r in results)
    rows = list(csv.DictReader((config.DATASET_DIR / "sample_output.csv").open(encoding="utf-8", newline="")))
    rows[0]["unallocated_budget_usd"] = "9999"
    broken = tmp_path / "broken.csv"
    with broken.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    bad = l4_regression.compare(config.DATASET_DIR / "sample_output.csv", broken)
    assert not bad[0].passed and sum(r.passed for r in bad) == 36


def test_the_report_has_a_summary_and_one_verdict_per_case(store, good):
    rows = mutate(good[0], "case_01", lambda cells, row: cells["decision_metrics_json"][0]["primary"].update(value=99.0))
    text = render(run(store, good, rows), None, "test")
    assert text.startswith("# Evaluation report") and "PASS 9 \u00b7 WARN 0 \u00b7 FAIL 1" in text
    assert all(f"### {c} \u2014 " in text for c in IDS) and "| L2 | primary value | FAIL | 1 | case_01 |" in text
    assert "FAIL [L2 primary value] " in text.split("### case_01")[1].split("### case_36")[0]
    assert max(len(line) for line in text.splitlines()) < 400


def test_the_evaluator_imports_no_engine_code():
    import ast
    import pathlib
    forbidden = {"agent.metrics", "agent.allocator", "agent.limits", "agent.comparisons", "agent.spec", "agent.runner"}
    root = pathlib.Path(__file__).resolve().parents[1] / "evaluation"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] + [f"{node.module}.{a.name}" for a in node.names] if isinstance(node, ast.ImportFrom) else []
            assert not forbidden & set(names), (path.name, names)


def test_a_partial_csv_is_judged_on_the_cases_it_contains_and_the_root_file_must_be_complete(store, good, tmp_path):
    from evaluation.main import DEFAULT_CSV, cases_in, main as evaluator_main
    rows, traces = good
    partial = tmp_path / "pilot.csv"
    partial.write_bytes(to_raw(rows[:3]))
    assert cases_in(partial.read_bytes(), store) == IDS[:3]
    code = evaluator_main(["--csv", str(partial), "--traces", str(traces), "--no-regression"])
    assert code == 0
    from agent import config
    assert (config.CODE_DIR / "cache" / "evaluation_pilot.md").exists()
    assert DEFAULT_CSV.name == "output.csv"
    # the same three rows are a FAIL when they claim to be the full output
    assert any(f.check == "case coverage" for r in evaluate_csv(to_raw(rows[:3]), store, traces).reports for f in r.findings)


# --- usage report (T71) --------------------------------------------------------------------------------
def test_the_usage_report_sums_the_log_and_the_traces(tmp_path):
    from evaluation.usage_report import build_report, parse_prices

    def line(model, purpose, i, o, hit=False, run="a"):
        return {"run_id": run, "purpose": purpose, "provider": "groq", "model": model, "input_tokens": i,
                "output_tokens": o, "cache_hit": hit, "seconds": 1.0}
    usage = [line("big", "narrative", 1000, 300), line("big", "narrative", 1200, 200, run="b"),
             line("small", "narrative", 500, 100), line("big", "creative_tiebreak", 300, 100), line("big", "narrative", 0, 0, hit=True)]
    traces = [{"spec": {"family": "BENCHMARK"}, "narrative": {"source": "llm", "rejected": [], "media_skipped": ["ad_1"]}},
              {"spec": {"family": "BENCHMARK"}, "narrative": {"source": "checkpoint", "rejected": [], "media_skipped": []}},
              {"narrative": {"source": "template", "rejected": ["no provider could answer (groq: rate limited)"], "media_skipped": []}},
              {"narrative": {"source": "pending", "rejected": [], "media_skipped": []}}]
    text = build_report(usage, traces, 4, {})
    assert "| groq | big | 3 | 1 | 2,500 | 600 | 3,100 |" in text and "| groq | small | 1 | 0 | 500 | 100 | 600 |" in text
    assert "| **Total** | | **4** | **1** | **3,000** | **700** | **3,700** |" in text
    assert "Model calls per request: 1.00" in text and "Input tokens per request: 750; output: 175; total: 925" in text
    assert "$0.00" in text and "not computed" in text
    assert "LLM-written text: 2 of 4" in text.replace("Cases with ", "") and "LLM answer was rejected or unavailable): 1" in text
    assert "| BENCHMARK | 2 | 2 | 0 | 0 | 0 |" in text and "| unknown | 2 | 0 | 0 | 0 | 1 |" in text
    assert "Cases still pending: 1" in text and "media description was skipped" in text and "2 process(es)" in text
    priced = build_report(usage, traces, 4, parse_prices("big=0.15:0.60,small=0.075:0.30"))
    assert "$0.0008 in total" in priced
