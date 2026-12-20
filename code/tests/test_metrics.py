import pytest

from agent.limits import LimitDecision
from agent.metrics import build_candidates, gate, meets, prepare
from agent.spec import parse_question
from agent.store import latest_outcome, latest_secondary


def candidates_for(store, case_id):
    req = store.requests[case_id]
    spec, no_limit = parse_question(req), LimitDecision(None, "cap", None)
    cands = build_candidates(store, req)
    for c in cands:
        prepare(c, req, spec, no_limit)
    return req, {(c.ad_id, c.scope_id): c for c in cands}


def test_case_25_exactly_at_floor_passes(store):
    req, cands = candidates_for(store, "case_25")
    c = cands[("ad_113", "scope_94")]
    assert (c.sec_num, c.sec_den, c.sec_rate_pct) == (47, 50, 94.0)
    assert req.secondary_operator == ">=" and req.secondary_limit_pct == 94.0
    assert c.meets_limit is True
    assert gate(c, req, store.scope["scope_94"].max_spend_usd, None) is None


def test_inclusive_limits():
    assert meets(10.0, "<=", 10.0) and not meets(10.01, "<=", 10.0)
    assert meets(94.0, ">=", 94.0) and not meets(93.99, ">=", 94.0)


def test_only_eligible_scopes_become_candidates(store):
    _, cands = candidates_for(store, "case_25")
    assert {s for _, s in cands} == {"scope_53", "scope_94"}
    assert all(store.scope[s].eligible == 1 for _, s in cands)


def test_gate_reasons(store):
    req, cands = candidates_for(store, "case_25")
    assert gate(cands[("ad_113", "scope_53")], req, 0.0, None) == "scope cap is $0"
    assert gate(cands[("ad_113", "scope_94")], req, 100.0, 0.0) == "ad limit is $0"
    assert gate(cands[("ad_114", "scope_94")], req, 100.0, None) == "secondary pending"
    assert gate(cands[("ad_116", "scope_94")], req, 100.0, None).startswith("secondary 90.00% misses")


def test_pending_primary_is_never_zero_or_funded(store):
    req = store.requests["case_13"]
    pending = [c for c in build_candidates(store, req) if c.primary_status == "pending"]
    for c in pending:
        assert c.outcomes is None and c.score is None
        assert gate(c, req, None, None) == "primary outcomes pending"


def test_pairs_with_several_deliveries_are_pooled_by_sums(store):
    pooled = 0
    for case_id, req in store.requests.items():
        for c in build_candidates(store, req):
            if len(c.delivery_ids) < 2:
                continue
            pooled += 1
            deliveries = [store.delivery[d] for d in c.delivery_ids]
            outcomes = [latest_outcome(store, d, req.success_event, req.as_of) for d in c.delivery_ids]
            secondary = [latest_secondary(store, d, req.secondary_metric, req.as_of) for d in c.delivery_ids]
            assert c.spend == pytest.approx(sum(d.spend_usd for d in deliveries))
            if all(o.status == "confirmed" for o in outcomes):
                assert c.outcomes == sum(o.value for o in outcomes)
            if all(s.status == "confirmed" for s in secondary):
                num, den = sum(s.numerator for s in secondary), sum(s.denominator for s in secondary)
                assert (c.sec_num, c.sec_den) == (num, den)
                assert c.sec_rate_pct == pytest.approx(100 * num / den)
            else:
                assert c.sec_rate_pct is None and c.meets_limit is None
    assert pooled == 10
