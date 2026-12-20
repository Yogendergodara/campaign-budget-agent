from datetime import date, timedelta

from agent.store import latest_outcome, latest_secondary, visible_limits


def count(index):
    return sum(len(v) for v in index.values())


def test_row_counts_match_database_strategy(store):
    assert len(store.scope) == 1239
    assert len(store.ad) == 221
    assert sum(a.ad_source == "campaign" for a in store.ad.values()) == 207
    assert len(store.delivery) == 2155
    assert count(store.outcomes_by_delivery) == 4571
    assert count(store.secondary_by_delivery) == 2193
    assert count(store.limits_by_scope_ad) == 792
    assert count(store.ab_by_delivery) == 210
    assert len(store.ab_by_comparison) == 98
    assert count(store.segments_by_delivery) == 594


def test_requests_loaded(store):
    assert len(store.requests) == 537
    assert len(store.sample_ids) == 37
    assert len(store.scopes_by_case) == 537


def test_all_30_campaigns_have_a_brief(store):
    assert len(store.brief) == 30
    assert {r.campaign_id for r in store.requests.values()} <= set(store.brief)
    assert "Starbucks" in store.brief["campaign_03"].text


def test_case_01_scopes(store):
    assert {s.scope_id for s in store.scopes_by_case["case_01"]} == {"scope_29", "scope_110"}


def test_case_01_secondary_pending_then_settled(store):
    req = store.requests["case_01"]
    delivery = next(d for d in store.deliveries_by_scope["scope_29"] if d.ad_id == "ad_12")
    view = latest_secondary(store, delivery.delivery_id, req.secondary_metric, req.as_of)
    assert (view.status, view.numerator, view.report_id) == ("pending", None, "secondary-report_04")
    assert view.settles_on == date(2026, 6, 8)
    # secondary-report_05 is reported on 2026-06-08, so it is invisible on 2026-06-05
    settled = latest_secondary(store, delivery.delivery_id, req.secondary_metric, date(2026, 6, 8))
    assert (settled.status, settled.numerator, settled.report_id) == ("confirmed", 0, "secondary-report_05")


def test_case_01_confirmed_values(store):
    req = store.requests["case_01"]
    delivery = next(d for d in store.deliveries_by_scope["scope_110"] if d.ad_id == "ad_13")
    out = latest_outcome(store, delivery.delivery_id, req.success_event, req.as_of)
    sec = latest_secondary(store, delivery.delivery_id, req.secondary_metric, req.as_of)
    assert (out.value, out.status) == (12, "confirmed")
    assert (sec.numerator, sec.denominator, sec.status) == (3, 25, "confirmed")


def test_measured_zero_is_confirmed_not_pending(store):
    report = next(o for o in store.outcomes_by_delivery["delivery_828"] if o.count == 0 and o.stage == "outcome")
    view = latest_outcome(store, report.delivery_id, report.event, report.reported_on)
    assert (view.value, view.status) == (0, "confirmed")


def test_no_visible_report_is_unavailable(store):
    report = store.outcomes_by_delivery["delivery_828"][0]
    day_before = report.reported_on - timedelta(days=1)
    view = latest_outcome(store, "delivery_828", report.event, day_before)
    assert (view.value, view.status, view.report_id) == (None, "unavailable", None)


def test_outcome_pending_is_null_not_zero(store):
    pending = next(o for v in store.outcomes_by_delivery.values() for o in v if o.count is None)
    view = latest_outcome(store, pending.delivery_id, pending.event, pending.reported_on)
    assert (view.value, view.status) == (None, "pending")


def test_latest_never_returns_a_future_report(store):
    for reports in store.outcomes_by_delivery.values():
        for r in reports:
            as_of = r.reported_on - timedelta(days=1)
            view = latest_outcome(store, r.delivery_id, r.event, as_of)
            assert view.report_id is None or any(
                x.report_id == view.report_id and x.reported_on <= as_of for x in reports)


def test_newest_restatement_wins(store):
    snapshots = {}
    for reports in store.outcomes_by_delivery.values():
        for r in reports:
            snapshots.setdefault((r.delivery_id, r.event), []).append(r)
    restated = [v for v in snapshots.values() if len(v) > 1]
    assert len(restated) == 167
    for group in restated:
        newest = max(group, key=lambda r: r.reported_on)
        view = latest_outcome(store, newest.delivery_id, newest.event, newest.reported_on)
        assert view.report_id == newest.report_id
        older = min(group, key=lambda r: r.reported_on)
        view = latest_outcome(store, older.delivery_id, older.event, older.reported_on)
        assert view.report_id == older.report_id


def test_visible_limits_ignores_rows_not_yet_effective(store):
    future = [x for v in store.limits_by_scope_ad.values() for x in v if x.effective_on > x.reported_on]
    assert len(future) == 68
    for limit in future:
        before = visible_limits(store, limit.scope_id, limit.ad_id, limit.reported_on)
        assert limit not in before
        after = visible_limits(store, limit.scope_id, limit.ad_id, limit.effective_on)
        assert limit in after


def test_visible_limits_newest_first(store):
    for (scope_id, ad_id), rows in store.limits_by_scope_ad.items():
        as_of = max(x.effective_on for x in rows)
        visible = visible_limits(store, scope_id, ad_id, as_of)
        keys = [(x.reported_on, x.effective_on) for x in visible]
        assert keys == sorted(keys, reverse=True)
