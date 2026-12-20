from datetime import date

from agent.allocator import allocate
from agent.limits import resolve_limit
from agent.models import AdLimit, Candidate
from agent.store import visible_limits


def cand(ad, scope, score, outcomes=10):
    return Candidate(ad, scope, [], 0.0, outcomes, "confirmed", 1, 10, "confirmed", 10.0, True, score, [])


def limit(limit_id, reported, effective, cap=None, remaining=None):
    return AdLimit(limit_id, "s", "a", cap, remaining, date.fromisoformat(effective), date.fromisoformat(reported), "r")


def test_ad_cap_then_scope_remainder_then_budget():
    # case_16 shape: a $30 ad cap inside a $75 scope, then the next ad takes the remaining $45
    steps = allocate(
        [cand("ad_70", "A", 6.64), cand("ad_69", "A", 3.62), cand("ad_70", "B", 4.56)],
        {"A": 75.0, "B": 89.0}, {("A", "ad_69"): 30.0}, 200.0)
    got = [(s.ad_id, s.scope_id, s.amount, s.binding) for s in steps.steps]
    assert got == [("ad_69", "A", 30.0, "ad_limit"), ("ad_70", "B", 89.0, "scope_cap"),
                   ("ad_70", "A", 45.0, "scope_cap")]
    assert steps.unallocated == 36.0


def test_budget_binds_and_ties_break_on_outcomes_then_ad_id():
    result = allocate([cand("ad_2", "A", 5.0, 8), cand("ad_1", "B", 5.0, 9), cand("ad_0", "C", 5.0, 9)],
                      {"A": None, "B": None, "C": 10.0}, {}, 25.0)
    assert [(s.ad_id, s.amount, s.binding) for s in result.steps] == [
        ("ad_0", 10.0, "scope_cap"), ("ad_1", 15.0, "budget")]
    assert result.unallocated == 0.0


def test_zero_ad_cap_gets_no_step():
    result = allocate([cand("a", "A", 1.0)], {"A": 50.0}, {("A", "a"): 0.0}, 100.0)
    assert result.steps == [] and result.unallocated == 100.0


def test_newest_visible_limit_wins_and_zero_capacity_blocks():
    old = limit("L1", "2026-01-01", "2026-01-01", cap=50)
    new = limit("L2", "2026-02-01", "2026-02-01", cap=0)
    assert resolve_limit([old, new]).amount == 0 and resolve_limit([new, old]).limit_id == "L2"
    assert resolve_limit([limit("L3", "2026-01-01", "2026-01-01", cap=40, remaining=0)]).amount == 0
    assert resolve_limit([]).amount is None


def test_future_next_release_row_never_becomes_the_binding_cap(store):
    checked = 0
    for (scope_id, ad_id), rows in store.limits_by_scope_ad.items():
        for future in (x for x in rows if x.effective_on > x.reported_on):
            decision = resolve_limit(visible_limits(store, scope_id, ad_id, future.reported_on))
            assert decision.limit_id != future.limit_id
            checked += 1
    assert checked == 68
