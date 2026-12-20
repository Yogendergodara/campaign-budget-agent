"""Independent re-computation from the raw rows.

Deliberately shares no code with agent/metrics, limits, allocator or comparisons: it reads the same raw rows (through
the read-only store loader) and applies the rules from docs/04_ALGORITHMS.md again, so one shared bug cannot pass both.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_EPS = 1e-9


def newest(rows, as_of):
    """The newest snapshot reported on or before as_of, or None."""
    seen = [r for r in rows if r.reported_on <= as_of]
    return max(seen, key=lambda r: r.reported_on, default=None)


def settled_only(req) -> bool:
    return "settled historical secondary rate" in req.question.lower()


@dataclass
class Pair:
    scope_id: str
    ad_id: str
    spend: float = 0.0
    outcomes: int | None = None
    out_status: str = "confirmed"
    num: int | None = None
    den: int | None = None
    sec_status: str = "confirmed"
    rate: float | None = None
    delivery_ids: list[str] = field(default_factory=list)
    report_ids: list[str] = field(default_factory=list)


def _status(parts: list[str]) -> str:
    return "pending" if "pending" in parts else "unavailable" if "unavailable" in parts else "confirmed"


def pool(store, req, scope_id: str, ad_id: str, deliveries) -> Pair:
    pair = Pair(scope_id, ad_id, spend=sum(d.spend_usd for d in deliveries), delivery_ids=[d.delivery_id for d in deliveries])
    out_parts, sec_parts, counts, nums, dens = [], [], [], [], []
    for d in deliveries:
        o = newest([x for x in store.outcomes_by_delivery.get(d.delivery_id, []) if x.event == req.success_event], req.as_of)
        s = newest([x for x in store.secondary_by_delivery.get(d.delivery_id, [])
                    if x.metric == req.secondary_metric and (not settled_only(req) or x.numerator is not None)], req.as_of)
        out_parts.append("unavailable" if o is None else "pending" if o.count is None else "confirmed")
        sec_parts.append("unavailable" if s is None else "pending" if s.numerator is None else "confirmed")
        pair.report_ids += [r.report_id for r in (o, s) if r is not None]
        if o is not None and o.count is not None:
            counts.append(o.count)
        if s is not None and s.numerator is not None:
            nums.append(s.numerator)
            dens.append(s.denominator)
    pair.out_status, pair.sec_status = _status(out_parts), _status(sec_parts)
    pair.outcomes = sum(counts) if pair.out_status == "confirmed" else None
    if pair.sec_status == "confirmed":
        pair.num, pair.den = sum(nums), sum(dens)
        if pair.den == 0:
            pair.sec_status = "unavailable"
        else:
            pair.rate = 100 * pair.num / pair.den
    return pair


def pairs(store, req) -> dict[tuple[str, str], Pair]:
    """Every (scope, ad) delivered by as_of in an eligible scope of the case, pooled by summing parts."""
    found = {}
    for scope in store.scopes_by_case.get(req.case_id, []):
        if scope.eligible != 1:
            continue
        by_ad: dict[str, list] = {}
        for d in store.deliveries_by_scope.get(scope.scope_id, []):
            if d.delivery_date <= req.as_of:
                by_ad.setdefault(d.ad_id, []).append(d)
        for ad_id, deliveries in by_ad.items():
            found[(scope.scope_id, ad_id)] = pool(store, req, scope.scope_id, ad_id, deliveries)
    return found


def binding_limit(store, scope_id: str, ad_id: str, as_of):
    """The newest limit row that is both reported and effective by as_of."""
    rows = [x for x in store.limits_by_scope_ad.get((scope_id, ad_id), [])
            if x.reported_on <= as_of and x.effective_on <= as_of]
    return max(rows, key=lambda x: (x.reported_on, x.effective_on), default=None)


def limit_amount(row) -> float | None:
    """None = no limit row. remaining_capacity of 0 means blocked."""
    if row is None:
        return None
    return 0.0 if row.remaining_capacity == 0 else row.max_spend_usd


def meets(rate: float, operator: str, limit: float) -> bool:
    return rate <= limit + _EPS if operator == "<=" else rate >= limit - _EPS


def unit_values(store, req, ad_id: str, scope_id: str) -> list[float]:
    """Net contribution per outcome in priority order: the question's per-ad value, signed finance terms, the request."""
    values = [float(m[1]) for m in re.finditer(r"\$(\d+(?:\.\d+)?)(?: per qualifying \w+)? for (ad_\d+)", req.question)
              if m[2] == ad_id]
    row = binding_limit(store, scope_id, ad_id, req.as_of)
    finance = re.search(r"contribution (?:is )?\$(\d+(?:\.\d+)?)", row.reason, re.I) if row else None
    if finance:
        values.append(float(finance[1]))
    if req.outcome_value_usd is not None:
        values.append(req.outcome_value_usd)
    return [v - (req.incentive_cost_usd or 0.0) for v in values]


def primary_values(pair: Pair, req, units: list[float]) -> list[float]:
    """Acceptable values of the objective for a confirmed pair (several only when the unit value is ambiguous)."""
    if pair.out_status != "confirmed" or pair.outcomes is None:
        return []
    if req.objective == "max_confirmed_outcomes":
        return [float(pair.outcomes)]
    if req.objective == "net_value":
        return [pair.outcomes * u - pair.spend for u in units]
    return [pair.spend / pair.outcomes] if pair.outcomes else []


def shared_cap(req) -> tuple[list[str], float] | None:
    """('shared cap covers ad_x and ad_y together', newest amount effective by as_of)."""
    ads = re.search(r"shared cap covers (ad_\d+) and (ad_\d+) together", req.question)
    caps = [(m[1], float(m[2])) for m in re.finditer(
        r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is|will be) \$(\d+(?:\.\d+)?)", req.question)
        if m[1] <= req.as_of.isoformat()]
    return (list(ads.groups()), max(caps)[1]) if ads and caps else None


def min_outcomes(req) -> int | None:
    m = re.search(r"at least (\d+) confirmed outcomes", req.question)
    return int(m[1]) if m else None


def closed_regions(req) -> list[str]:
    return re.findall(r"(?:^|[.!?]\s+)([A-Z][\w'-]*(?: [A-Z][\w'-]*)*) is closed for this buy", req.question)


def is_single_block(req) -> bool:
    return bool(re.search(r"complete block|no partial block|full-budget alternatives", req.question, re.I))


def is_bundle(req) -> bool:
    return "fixed booking options" in req.question


def uses_unchecked_rule(req) -> bool:
    """Rules this evaluator does not re-derive, so its own greedy plan is not compared for these cases."""
    return is_single_block(req) or is_bundle(req) or "Placement approval requires the shipped creative" in req.question


def own_greedy(store, req, found: dict[tuple[str, str], Pair]) -> dict[tuple[str, str], float]:
    """The plain greedy plan: rank by the objective, fill min(budget left, scope cap left, ad limit, shared cap)."""
    cap = shared_cap(req)
    closed = [r.lower() for r in closed_regions(req)]
    ranked = []
    for (scope_id, ad_id), p in found.items():
        scope = store.scope[scope_id]
        amount = limit_amount(binding_limit(store, scope_id, ad_id, req.as_of))
        if (scope.max_spend_usd is not None and scope.max_spend_usd <= 0) or (amount is not None and amount <= 0):
            continue
        if (scope.region or "").lower() in closed or p.out_status != "confirmed" or not p.outcomes:
            continue
        if p.sec_status != "confirmed" or not meets(p.rate, req.secondary_operator, req.secondary_limit_pct):
            continue
        if min_outcomes(req) is not None and p.outcomes < min_outcomes(req):
            continue
        units = unit_values(store, req, ad_id, scope_id)
        if req.objective == "net_value" and not units:
            continue
        score = {"cost_per_outcome": p.spend / p.outcomes,
                 "max_confirmed_outcomes": -p.outcomes / p.spend,
                 "net_value": -(p.outcomes * (units[0] if units else 0) - p.spend) / p.spend}[req.objective]
        ranked.append((score, -p.outcomes, ad_id, scope_id, amount, scope.max_spend_usd))
    left, scope_left, shared_left, plan = req.budget_usd, {}, cap[1] if cap else math.inf, {}
    for _, _, ad_id, scope_id, ad_cap, scope_cap in sorted(ranked, key=lambda r: r[:4]):
        scope_left.setdefault(scope_id, math.inf if scope_cap is None else scope_cap)
        room = [left, scope_left[scope_id], math.inf if ad_cap is None else ad_cap,
                shared_left if cap and ad_id in cap[0] else math.inf]
        amount = min(room)
        if amount > 0:
            plan[(scope_id, ad_id)] = plan.get((scope_id, ad_id), 0.0) + amount
            left -= amount
            scope_left[scope_id] -= amount
            shared_left -= amount if cap and ad_id in cap[0] else 0
    return plan
