import collections
from datetime import date

from agent.limits import classify_reason, parse_test_terms, resolve_limit
from agent.models import TestTerms as Terms
from agent.store import visible_limits


def all_limits(store):
    return [x for rows in store.limits_by_scope_ad.values() for x in rows]


def test_no_limit_reason_is_unmatched(store):
    rows = all_limits(store)
    assert len(rows) == 792
    assert [x.limit_id for x in rows if classify_reason(x.reason) is None] == []


def test_kind_counts(store):
    kinds = collections.Counter(classify_reason(x.reason) for x in all_limits(store))
    assert (kinds["block"], kinds["finance"], kinds["test_terms"]) == (20, 30, 10)
    assert classify_reason("Signed indivisible booking for the next flight: $131 total. No partial placement.") == "block"
    assert classify_reason("Approved local backup capacity.") == "cap"
    assert classify_reason("The creative names the other market's parlour.") == "creative_rule"
    assert classify_reason("The available stock supports only $30 of additional spend for this version in the scope.") == "cap"


def test_case_50_test_terms(store):
    limit = next(x for x in all_limits(store) if x.limit_id == "ad-limit_10")
    terms = parse_test_terms(limit.reason, limit.reported_on)
    assert terms == Terms(per_arm_usd=22.0, one_time_fee_usd=6.0, required_per_arm=15, available_per_arm=34,
                          per_day=18, review_days=2, start=date(2026, 1, 28))
    assert 2 * terms.per_arm_usd + terms.one_time_fee_usd == 50  # 2 x $22 + $6
    decision = resolve_limit(visible_limits(store, limit.scope_id, limit.ad_id, store.requests["case_50"].as_of))
    assert (decision.kind, decision.amount, decision.tests) == ("test_terms", 47.0, (terms,))


def test_no_setup_charge_means_a_zero_fee(store):
    limit = next(x for x in all_limits(store) if x.limit_id == "ad-limit_22")
    assert parse_test_terms(limit.reason, limit.reported_on).one_time_fee_usd == 0.0


def test_finance_row_carries_price_and_unit_value(store):
    decision = resolve_limit(visible_limits(store, "scope_340", "ad_101", store.requests["case_59"].as_of))
    assert (decision.kind, decision.amount, decision.unit_value_usd) == ("finance", 135.0, 9.2)
