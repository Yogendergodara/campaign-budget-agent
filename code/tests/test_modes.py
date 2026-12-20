import json
from dataclasses import replace

import pytest

from agent import runner
from agent.allocator import allocate, allocate_single_block
from agent.limits import LimitDecision
from agent.metrics import unit_value
from agent.models import Candidate
from agent.runner import plan_case, run_case
from agent.spec import QuestionSpec, SharedCap, parse_question


def plan(store, case_id, spec=None):
    req = store.requests[case_id]
    return plan_case(store, req, spec or parse_question(req))


def steps(p):
    return [(s.ad_id, s.scope_id, s.amount, s.binding) for s in p.result.steps]


def block(ad, scope, price, projected, net=None):
    c = Candidate(ad, scope, [], 100.0, 10, "confirmed", 1, 10, "confirmed", 10.0, True, 1.0, [])
    c.block_price, c.projected, c.net_per_outcome = price, projected, net
    return c


# T33 single block -------------------------------------------------------------------------------
def test_case_54_books_the_one_block_with_more_projected_outcomes(store):
    p = plan(store, "case_54")
    assert steps(p) == [("ad_41", "scope_336", 150.0, "block")] and p.result.unallocated == 10
    projected = {c.ad_id: c.projected for c in p.candidates}
    assert projected == {"ad_41": 11, "ad_42": 7}  # floor(150 x 108 / 1453.08), floor(71 x 156 / 1453.08)


def test_case_63_books_one_block_at_its_signed_price(store):
    assert steps(plan(store, "case_63")) == [("ad_28", "scope_345", 131.0, "block")]


def test_every_single_block_case_books_at_most_one_full_block(store):
    cases = [c for c in store.requests if c not in store.sample_ids
             and parse_question(store.requests[c]).allocation_mode == "single_block"]
    assert len(cases) == 20
    for case_id in cases:
        p = plan(store, case_id)
        assert len(p.result.steps) <= 1
        for s in p.result.steps:
            assert s.amount == p.limits[(s.scope_id, s.ad_id)].amount  # exactly the signed price


def test_net_value_block_with_no_positive_net_books_nothing(store):
    p = plan(store, "case_470")
    assert p.result.steps == [] and p.result.unallocated == store.requests["case_470"].budget_usd


def test_block_mode_unit_rules():
    blocks = [block("a", "S", 100, 5), block("b", "S", 60, 5), block("c", "S", 120, 9)]
    assert [s.ad_id for s in allocate_single_block(blocks, {"S": None}, 110, False).steps] == ["b"]  # 120 > budget
    assert allocate_single_block(blocks, {"S": 90}, 200, False).steps[0].ad_id == "b"  # 100, 120 exceed scope cap
    negative = [block("a", "S", 100, 5, net=10)]  # 5 x 10 - 100 < 0
    assert allocate_single_block(negative, {"S": None}, 200, True).steps == []


# T34 threshold ----------------------------------------------------------------------------------
def test_threshold_excludes_an_unproven_option_and_logs_it_in_the_trace(store, tmp_path, monkeypatch):
    req = store.requests["case_43"]
    spec = parse_question(req).model_copy(update={"min_confirmed_outcomes": 12})
    monkeypatch.setattr(runner, "parse_question", lambda _: spec)
    run_case(store, "case_43", tmp_path)
    trace = json.loads((tmp_path / "case_43.json").read_text(encoding="utf-8"))
    excluded = {c["ad_id"]: c["excluded_reason"] for c in trace["candidates"]}
    assert excluded["ad_42"] == "unproven: 11 confirmed outcomes, needs at least 12"
    assert excluded["ad_41"] is None
    assert trace["spec"]["min_confirmed_outcomes"] == 12


def test_threshold_in_the_data_is_met_by_every_option(store):
    p = plan(store, "case_43")
    assert all(c.excluded_reason is None for c in p.candidates)


# T35 net-value terms ----------------------------------------------------------------------------
def test_case_36_uses_the_per_ad_values_from_the_question(store):
    p = plan(store, "case_36")
    assert {c.ad_id: c.net_per_outcome for c in p.candidates} == {"ad_09": 22.0, "ad_11": 25.0}
    assert steps(p)[0][:2] == ("ad_09", "scope_1379")  # 3.59 net per dollar beats 3.18


def test_case_59_uses_finance_terms_minus_the_request_incentive(store):
    p = plan(store, "case_59")
    net = {c.ad_id: c.net_per_outcome for c in p.candidates}
    assert net == {"ad_101": pytest.approx(9.20 - 0.55), "ad_102": pytest.approx(6.30 - 0.55)}
    assert steps(p) == [("ad_101", "scope_340", 135.0, "block")]  # 21 x 8.65 - 135 = 46.65 beats 28 x 5.75 - 135


def test_unit_value_priority_is_question_then_finance_then_request(store):
    req = replace(store.requests["case_36"], outcome_value_usd=30.0, incentive_cost_usd=1.0)
    spec = QuestionSpec(family="NET_VALUE_TERMS", per_ad_value_usd={"ad_09": 22.0})
    finance = LimitDecision(135.0, "finance", "L", unit_value_usd=9.2)
    assert unit_value(req, spec, finance, "ad_09") == 21.0
    assert unit_value(req, spec, finance, "ad_11") == pytest.approx(8.2)
    assert unit_value(req, spec, LimitDecision(None, "cap", None), "ad_11") == 29.0


# T36 required creative --------------------------------------------------------------------------
def test_case_61_picks_ad_64_for_the_required_creative(store):
    p = plan(store, "case_61")
    assert steps(p)[0][:2] == ("ad_64", "scope_1087")
    assert p.facts["creative_match"]["ad_id"] == "ad_64"
    reasons = {c.ad_id: c.excluded_reason for c in p.candidates}
    assert reasons["ad_63"].startswith("does not use the required creative")


def test_a_tied_creative_match_gates_nothing(store):
    p = plan(store, "case_157")
    assert p.facts["creative_match"]["ad_id"] is None
    assert all(c.excluded_reason is None or "creative" not in c.excluded_reason for c in p.candidates)


# T37 benchmark ----------------------------------------------------------------------------------
def test_case_46_benchmark_delivery_is_not_usable_for_three_reasons(store):
    check = plan(store, "case_46").facts["benchmark"]
    assert check["delivery_id"] == "delivery_1963" and check["usable"] is False
    assert len(check["reasons"]) == 3
    assert "outbound_click" in check["reasons"][0] and "two_channel_publication_failure_rate" in check["reasons"][1]
    assert "not an eligible scope" in check["reasons"][2]


# T38 claimed winner (sample case_22) ------------------------------------------------------------
def test_case_22_install_leader_is_not_funded_and_why(store):
    claim = {x["scope_id"]: x for x in plan(store, "case_22").facts["claim"]}
    texas, colorado = claim["scope_23"], claim["scope_109"]
    assert (texas["ad_id"], texas["claim_count"], texas["funded"]) == ("ad_98", 51, False)
    assert texas["reason"].startswith("ranked behind ad_99 on cost_per_outcome")
    assert (colorado["ad_id"], colorado["reason"]) == ("ad_97", "secondary pending")
    assert all(x["claim_event"] == "attributed_new_app_install" for x in claim.values())
    assert claim["scope_106"]["reason"] == "scope is not eligible for this case"


def test_deck_claim_resolves_to_the_decks_own_event(store):
    claim = plan(store, "case_37").facts["claim"]
    assert {x["claim_event"] for x in claim} == {"planning_deck_credited_outcomes"}
    assert claim[0]["ad_id"] == "ad_97" and claim[0]["funded"] is False


# T39 pooled metric and headroom (sample cases) --------------------------------------------------
def test_case_06_pooled_cost_per_download(store):
    pooled = plan(store, "case_06").facts["pooled"]
    assert pooled[0]["ad_id"] == "ad_27" and pooled[0]["spend"] == 105.0 and pooled[0]["outcomes"] == 37
    assert round(pooled[0]["cost_per_outcome"], 2) == 2.84


def test_case_10_texas_could_take_three_more_dollars(store):
    room = plan(store, "case_10").facts["headroom"]
    assert room == [{"scope_id": "scope_36", "ad_id": "ad_41", "usd": 3.0}]  # California is at its cap


# shared cap -------------------------------------------------------------------------------------
def test_case_82_shared_cap_limits_the_two_ads_together(store):
    p = plan(store, "case_82")
    assert steps(p) == [("ad_135", "scope_1381", 72.0, "ad_limit"), ("ad_136", "scope_1382", 38.0, "shared_cap")]
    assert sum(s.amount for s in p.result.steps) == 110


def test_shared_cap_unit_rule():
    cands = [block("a", "S1", 0, 0), block("b", "S2", 0, 0)]
    for i, c in enumerate(cands):
        c.score = float(i)
    result = allocate(cands, {"S1": None, "S2": None}, {}, 100.0, SharedCap(ad_ids=["a", "b"], amount_usd=60.0))
    assert [(s.ad_id, s.amount) for s in result.steps] == [("a", 60.0)] and result.unallocated == 40.0
