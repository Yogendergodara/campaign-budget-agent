import collections
from dataclasses import replace
from datetime import date

import pytest

from agent.allocator import allocate_options
from agent.comparisons import (
    analyze_ab, best_segment, changed_elements, clock, comparisons_of_case, opening_segment, plan_test, segment_stats,
)
from agent.metrics import build_candidates
from agent.models import BookingOption, Leg
from agent.models import TestTerms as Terms
from agent.runner import plan_case
from agent.spec import parse_question
from agent.store import latest_secondary


def finding(store, case_id, comparison_id, **req_changes):
    req = replace(store.requests[case_id], **req_changes)
    return analyze_ab(store, req, parse_question(req), comparison_id)


def arm(f, arm_id):
    return next(a for a in f.arms if a.arm_id == arm_id)


# T40 A/B analysis -------------------------------------------------------------------------------
def test_case_01_ab_test_numbers_match_the_sample(store):
    f = finding(store, "case_01", "ab-test_01")
    video, text = arm(f, "arm_01").candidate, arm(f, "arm_02").candidate
    assert (video.spend, video.outcomes, video.spend / video.outcomes, video.sec_rate_pct, video.meets_limit) == \
           (72.0, 12, 6.0, 12.0, False)
    assert (text.spend, text.outcomes, text.spend / text.outcomes, text.sec_rate_pct, text.meets_limit) == \
           (72.0, 8, 9.0, 4.0, True)
    assert f.varied == ["attachment (video versus text only)"] and f.isolated
    assert f.winner == "arm_01" and f.credit is None  # video is cheaper but misses the limit and is the control


def test_a_comparison_reported_after_as_of_is_not_available(store):
    assert finding(store, "case_01", "ab-test_01", as_of=date(2026, 6, 2)) is None


def test_arm_pooling_sums_parts_instead_of_averaging_rates(store):
    f = finding(store, "case_412", "ab-test_412")
    treatment = arm(f, "arm_02").candidate
    assert len(treatment.delivery_ids) == 2 and not arm(f, "arm_02").excluded
    req = store.requests["case_412"]
    parts = [latest_secondary(store, d, req.secondary_metric, req.as_of) for d in treatment.delivery_ids]
    assert (treatment.sec_num, treatment.sec_den) == (sum(p.numerator for p in parts), sum(p.denominator for p in parts))
    assert treatment.sec_rate_pct == pytest.approx(100 * treatment.sec_num / treatment.sec_den)


def test_a_pending_arm_is_pending_not_zero(store):
    f = finding(store, "case_58", "ab-test_58")
    treatment = arm(f, "arm_02").candidate
    assert (treatment.outcomes, treatment.primary_status) == (None, "pending")
    assert f.credit is None and f.winner is None


def test_two_changed_elements_are_not_isolated_and_get_no_credit(store):
    f = finding(store, "case_32", "ab-test_32")
    assert f.varied == ["cup composition", "featured flavor"]
    assert (f.isolated, f.credit) == (False, None)


def test_only_a_single_identified_change_is_isolated():
    assert changed_elements(["Added an opening line to the existing ad copy."], []) == (["opening line"], True)
    two = changed_elements(["Added an opening line to the existing ad copy. The CTA changed from A to B."], [])
    assert len(two[0]) == 2
    assert changed_elements(["The planned comparison changed the presentation."], []) == (
        ["presentation (not visible in the ad catalog)"], False)
    assert changed_elements(["nothing recognisable"], []) == (["an unidentified change"], False)


def test_every_comparison_of_a_scored_case_is_analyzed_by_as_of(store):
    scored = [c for c in store.requests if c not in store.sample_ids]
    analyzed = [(c, i) for c in scored for i in comparisons_of_case(store, c)
                if analyze_ab(store, store.requests[c], parse_question(store.requests[c]), i)]
    assert len(analyzed) == 96


# T3B assignment audit ---------------------------------------------------------------------------
def test_refill_deliveries_are_exactly_the_ones_outside_the_control_scope(store):
    """The rule: only deliveries in the control's scope belong to an arm. The data labels the others 'Refill'."""
    seen = collections.Counter()
    for comparison_id, rows in store.ab_by_comparison.items():
        control_scope = store.delivery[min(rows, key=lambda r: (r.arm_id, r.delivery_id)).delivery_id].scope_id
        for r in rows:
            outside = store.delivery[r.delivery_id].scope_id != control_scope
            assert outside == r.assignment_method.startswith("Refill delivery"), comparison_id
            seen[outside] += 1
    assert seen[True] == 4  # case_52, case_219, case_541, case_596


def test_case_52_excludes_the_refill_delivery_and_the_control_wins(store):
    f = finding(store, "case_52", "ab-test_52")
    treatment = arm(f, "arm_02")
    assert treatment.candidate.delivery_ids == ["delivery_622"]
    assert [d for d, _ in treatment.excluded] == ["delivery_623"]
    control = arm(f, "arm_01").candidate
    assert round(control.spend / control.outcomes, 2) == 7.34
    assert round(treatment.candidate.spend / treatment.candidate.outcomes, 2) == 8.80  # pooled with the refill it looks better
    assert f.winner == "arm_01" and f.credit is None


@pytest.mark.parametrize("case_id", ["case_219", "case_541", "case_596"])
def test_other_refill_cases_exclude_the_refill_block(store, case_id):
    (comparison_id,) = comparisons_of_case(store, case_id)
    f = finding(store, case_id, comparison_id)
    assert [len(a.excluded) for a in f.arms] == [0, 1]


# T42 segments -----------------------------------------------------------------------------------
def test_case_34_cta_per_100_playbacks(store):
    plan = plan_case(store, store.requests["case_34"], parse_question(store.requests["case_34"]))
    best = best_segment(plan.segments)
    opening = opening_segment(plan.segments, best)
    assert (best.segment_report_id, best.window) == ("video-segment_473", "00:04\u201300:07.8")
    assert (round(best.per_100, 2), round(opening.per_100, 2)) == (5.28, 0.71)


def test_case_01_best_segment_is_the_phone_shot(store):
    plan = plan_case(store, store.requests["case_01"], parse_question(store.requests["case_01"]))
    assert best_segment(plan.segments).window == "00:03\u201300:04"


def test_segments_after_as_of_are_ignored(store):
    req = replace(store.requests["case_34"], as_of=date(2026, 6, 1))
    assert segment_stats(store, req, ["delivery_520"]) == []


def test_clock_format():
    assert (clock(3000), clock(4000), clock(7800), clock(65000)) == ("00:03", "00:04", "00:07.8", "01:05")


# T43 test planner -------------------------------------------------------------------------------
def proposal(store, case_id):
    return plan_case(store, store.requests[case_id], parse_question(store.requests[case_id])).proposal


def test_case_636_test_fits_with_ten_to_spare(store):
    plan = proposal(store, "case_636").plan
    assert (plan.estimated_cost_usd, plan.available_for_test_usd, plan.fits_budget) == (50.0, 60.0, True)


def test_case_637_is_short_by_twenty(store):
    plan = proposal(store, "case_637").plan
    assert (plan.estimated_cost_usd, plan.available_for_test_usd, plan.fits_budget) == (50.0, 30.0, False)
    assert plan.available_for_test_usd - plan.estimated_cost_usd == -20


def test_case_50_cost_and_deadline_come_from_the_quote(store):
    plan = proposal(store, "case_50").plan
    assert plan.estimated_cost_usd == 2 * 22 + 6
    assert (plan.result_date, plan.fits_deadline) == (date(2026, 1, 31), True)  # 01-28 + 1 delivery day + 2 review days
    assert proposal(store, "case_50").ad_id == "ad_01"  # the ad whose limit row carries the test slot


def test_case_138_deadline_is_met_only_on_the_last_day(store):
    plan = proposal(store, "case_138").plan
    assert (plan.result_date, plan.fits_deadline) == (date(2026, 12, 13), True)


def test_case_433_picks_the_accelerated_slot_because_standard_reports_late(store):
    plan = proposal(store, "case_433").plan
    assert plan.option == "Accelerated" and plan.estimated_cost_usd == 22.0
    assert plan.fits_budget and plan.fits_deadline and plan.result_date == date(2026, 2, 25)
    assert "Standard costs $28" in plan.why and "after the 2026-02-25 deadline" in plan.why


def test_case_459_no_option_fits_and_the_reasons_are_stated(store):
    plan = proposal(store, "case_459").plan  # Accelerated has 13 approved users for 16 needed, Standard is a day late
    assert plan.fits_budget and plan.fits_deadline is False
    assert plan.why.startswith("No option fits.")
    assert "needs 16 per arm but only 13 are available" in plan.why and "after the 2026-02-25 deadline" in plan.why


def test_two_options_that_both_fit_pick_the_larger_sample():
    quotes = (Terms(name="Small", total_usd=10, required_per_arm=10, available_per_arm=20),
              Terms(name="Large", total_usd=15, required_per_arm=18, available_per_arm=20))
    assert plan_test(None, quotes, 100.0).option == "Large"
    assert plan_test(None, quotes, 12.0).option == "Small"  # the large one no longer fits the balance
    assert plan_test(None, (Terms(name="Big", total_usd=50),), 10.0).fits_budget is False


def test_question_terms_override_the_quote():
    plan = plan_test(Terms(per_arm_usd=30.0), (Terms(per_arm_usd=22.0, one_time_fee_usd=6.0),), 100.0)
    assert plan.estimated_cost_usd == 66.0  # 2 x 30 + the quote's $6 setup


# leftovers --------------------------------------------------------------------------------------
def test_case_293_books_both_standalone_options_inside_the_combined_rate(store):
    plan = plan_case(store, store.requests["case_293"], parse_question(store.requests["case_293"]))
    assert [(s.ad_id, s.scope_id, s.amount) for s in plan.result.steps] == [
        ("ad_13", "scope_291", 60.0), ("ad_12", "scope_292", 60.0)]  # 20 orders; (3+1)/(20+20) = 10%, inclusive
    assert plan.result.unallocated == 0


def test_case_442_market_cap_forces_the_bundle(store):
    plan = plan_case(store, store.requests["case_442"], parse_question(store.requests["case_442"]))
    assert sorted((s.ad_id, s.amount) for s in plan.result.steps) == [("ad_12", 58.0), ("ad_13", 42.0)]
    assert plan.result.unallocated == 20.0  # Seattle video alone is 15% uninstalls, above the 12% market cap


def test_booking_option_rules():
    a = BookingOption("A", (Leg("x", "S", 60, 12, 3, 20),))
    b = BookingOption("B", (Leg("y", "B", 60, 8, 1, 20),))
    bundle = BookingOption("Bundle", (Leg("x", "S", 42, 10, 1, 12), Leg("y", "B", 58, 7, 1, 18)))
    where = {("x", "S"): ("s1", None), ("y", "B"): ("s2", None)}
    caps = {"s1": None, "s2": None}
    both = allocate_options([a, b, bundle], where, caps, 120, "<=", 10)
    assert sorted(s.amount for s in both.steps) == [60, 60]  # the bundle overlaps both, so it is never mixed in
    tight = allocate_options([a, b, bundle], where, caps, 110, "<=", 10)
    assert sorted(s.amount for s in tight.steps) == [42, 58]  # A + B ($120) no longer fits, the bundle ($100) does
    assert tight.unallocated == 10
    capped = allocate_options([a, b, bundle], where, {"s1": 50, "s2": None}, 120, "<=", 10)
    assert sorted(s.amount for s in capped.steps) == [42, 58]  # A ($60) breaks s1's $50 cap, so A + B is out
    assert allocate_options([a], where, caps, 120, "<=", 10).steps == []  # 15% misses the limit


def test_settled_snapshot_skips_the_pending_one(store):
    req = store.requests["case_189"]
    latest = latest_secondary(store, "delivery_947", req.secondary_metric, req.as_of)
    settled = latest_secondary(store, "delivery_947", req.secondary_metric, req.as_of, settled_only=True)
    assert (latest.status, settled.status, settled.numerator, settled.denominator) == ("pending", "confirmed", 85, 98)
    by_ad = {c.ad_id: c for c in build_candidates(store, req, settled=True)}
    assert by_ad["ad_140"].sec_status == "confirmed"


def test_case_189_states_the_default_and_keeps_it(store):
    spec = parse_question(store.requests["case_189"])
    assert spec.secondary_snapshot == "latest"
    plan = plan_case(store, store.requests["case_189"], spec)
    assert [s.ad_id for s in plan.result.steps] == ["ad_139"]  # ad_140's latest audit is pending: deferred
    assert parse_question(store.requests["case_54"]).secondary_snapshot == "settled"
    assert parse_question(store.requests["case_43"]).secondary_snapshot == "latest"


def test_followup_test_only_when_the_settled_count_is_zero(store):
    zero = proposal(store, "case_55")  # ad_46 has a settled count of 0
    assert zero.ad_id == "ad_46" and zero.reason == "ad_46 has a settled count of zero"
    assert proposal(store, "case_83") is None  # ad_75 is pending, not zero


# T3C same-master comparisons ----------------------------------------------------------------------
def test_case_126_the_played_window_identifies_the_changed_element(store):
    (comparison_id,) = comparisons_of_case(store, "case_126")
    f = finding(store, "case_126", comparison_id)
    assert f.varied == ["served video window (00:06.3\u201300:11.5 versus 00:00\u201300:05.2)"]
    assert f.isolated and f.winner == "arm_02"
    assert f.credit == f.varied[0]  # isolated, the treatment arm wins and meets the limit


def test_a_window_change_plus_a_cta_change_is_not_isolated(store):
    (comparison_id,) = comparisons_of_case(store, "case_127")
    f = finding(store, "case_127", comparison_id)
    assert len(f.varied) == 2 and "CTA" in f.varied and not f.isolated and f.credit is None


def test_same_windows_or_no_segments_stay_unidentified():
    ads = []
    text = ["The planned comparison changed the presentation."]
    assert changed_elements(text, ads, ("00:00\u201300:05", "00:00\u201300:05"))[1] is False
    assert changed_elements(text, ads, (None, None))[1] is False
    assert changed_elements(text, ads, ("00:00\u201300:05", "00:06\u201300:09"))[1] is True
