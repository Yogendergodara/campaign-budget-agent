import collections
from dataclasses import replace
from datetime import date

from agent.models import TestTerms as Terms
from agent.spec import parse_question

SCORED = lambda store: [r for c, r in store.requests.items() if c not in store.sample_ids]  # noqa: E731


def spec_of(store, case_id, question=None, **changes):
    req = store.requests[case_id]
    return parse_question(replace(req, **({"question": question} if question else {}), **changes))


def test_every_scored_case_gets_a_family(store):
    families = collections.Counter(parse_question(r).family for r in SCORED(store))
    assert sum(families.values()) == 500
    assert set(families) == {"ALLOCATE", "BENCHMARK", "CREDIT_EDIT", "DECK_CHECK", "CAPACITY", "REVISE_TEST",
                             "PLACEMENT_REVIEW", "SINGLE_BLOCK", "NET_VALUE_TERMS", "TEST_PRICED"}


def test_unknown_fields_stay_rare(store):
    unknown = [r.case_id for r in SCORED(store) if parse_question(r).unknown_fields]
    assert len(unknown) < 50  # target: under 10% of the scored cases


def test_at_least_n_confirmed_outcomes(store):
    assert spec_of(store, "case_43").min_confirmed_outcomes == 9


def test_single_block_and_projection_rounding(store):
    spec = spec_of(store, "case_54")
    assert (spec.allocation_mode, spec.project_floor, spec.family) == ("single_block", True, "SINGLE_BLOCK")
    assert spec_of(store, "case_59").allocation_mode == "single_block"  # "full-budget alternatives"
    assert spec_of(store, "case_43").allocation_mode == "greedy"


def test_per_ad_values_from_the_question(store):
    assert spec_of(store, "case_36").per_ad_value_usd == {"ad_09": 22.0, "ad_11": 25.0}
    not_effective_yet = store.requests["case_36"].question.replace("2026-12-15", "2026-12-17")
    spec = spec_of(store, "case_36", not_effective_yet)
    assert spec.per_ad_value_usd == {} and "per_ad_value_usd" in spec.unknown_fields


def test_shared_cap_uses_the_newest_cap_effective_by_as_of(store):
    cap = spec_of(store, "case_82").shared_cap
    assert (cap.ad_ids, cap.amount_usd) == (["ad_135", "ad_136"], 110.0)
    assert spec_of(store, "case_82", as_of=date(2026, 10, 1)).shared_cap.amount_usd == 133.0


def test_reference_delivery_and_required_creative(store):
    assert spec_of(store, "case_46").reference_delivery_id == "delivery_1963"
    assert spec_of(store, "case_61").required_creative == "football-season first-app-session explainer"


def test_priced_test_terms_and_deadlines(store):
    assert spec_of(store, "case_91").test == Terms(per_arm_usd=24.0)
    assert spec_of(store, "case_121").test == Terms(per_arm_usd=27.0, one_time_fee_usd=6.0)
    assert spec_of(store, "case_50").test.result_by == date(2026, 1, 31)
    assert spec_of(store, "case_138").test.result_by == date(2026, 12, 13)


def test_conditional_followup_and_closed_region(store):
    assert spec_of(store, "case_55").followup_if_zero_ad == "ad_46"
    assert spec_of(store, "case_04").excluded_regions == ["Boston"]


def test_claim_metric_and_sub_questions(store):
    assert spec_of(store, "case_22").claim_metric == "installs"
    assert spec_of(store, "case_37").claim_metric == "deck credits fulfilled first app orders"
    assert spec_of(store, "case_65").claim_metric == "announcements scheduled"
    assert spec_of(store, "case_06").sub_questions == ["pooled_cpo"]
    assert spec_of(store, "case_10").sub_questions == ["headroom"]


def test_a_trigger_without_an_extraction_is_reported_unknown(store):
    spec = spec_of(store, "case_43", "Require at least some confirmed outcomes. The shared cap is generous.")
    assert spec.min_confirmed_outcomes is None
    assert {"min_confirmed_outcomes", "shared_cap"} <= set(spec.unknown_fields)
