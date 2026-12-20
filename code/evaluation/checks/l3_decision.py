"""L3: the plan respects the client: budget, eligibility, caps, binding limits, gates, modes, a priced test."""
from __future__ import annotations

import re
from datetime import date

from evaluation import recompute as rc
from evaluation.checks.common import CaseCtx, Finding, fail, warn

_TOL = 0.01
_MONTHS = ("January February March April May June July August September October November December").split()


def _deadline(req) -> date | None:
    m = re.search(r"\b(?:by|on)(?: the)? (" + "|".join(_MONTHS) + r") (\d{1,2})\b", req.question)
    if not m:
        return None
    day = date(req.as_of.year, _MONTHS.index(m[1]) + 1, int(m[2]))
    return day if day >= req.as_of else day.replace(year=req.as_of.year + 1)


def _budget(ctx: CaseCtx, allocated: float) -> list[Finding]:
    unallocated = float(ctx.row["unallocated_budget_usd"])
    out = []
    if abs(allocated + unallocated - ctx.req.budget_usd) > _TOL:
        out.append(fail("L3", "budget", f"allocations {allocated:g} + unallocated {unallocated:g} != budget {ctx.req.budget_usd:g}"))
    if unallocated < 0 or any(a["allocation_usd"] < 0 for a in ctx.cells["allocations_json"]):
        out.append(fail("L3", "budget", "a negative amount"))
    return out


def _caps(ctx: CaseCtx) -> list[Finding]:
    """Eligible scope, cap above zero, scope total within its cap, each amount within its binding ad limit."""
    store, req, out, per_scope = ctx.store, ctx.req, [], {}
    for a in ctx.cells["allocations_json"]:
        scope_id, ad_id, amount = a["scope"]["scope_id"], a["ad_variant_id"], a["allocation_usd"]
        scope = store.scope.get(scope_id)
        per_scope[scope_id] = per_scope.get(scope_id, 0.0) + amount
        if scope is None or scope.case_id != ctx.case_id or scope.eligible != 1:
            out.append(fail("L3", "eligibility", f"{scope_id} is not an eligible scope of {ctx.case_id}"))
            continue
        row = rc.binding_limit(store, scope_id, ad_id, req.as_of)
        limit = rc.limit_amount(row)
        if limit is not None and amount > limit + _TOL:
            out.append(fail("L3", "ad limit", f"{ad_id} in {scope_id}: {amount:g} > binding limit {limit:g} ({row.limit_id})"))
        if scope.max_spend_usd is not None and scope.max_spend_usd <= 0:
            out.append(fail("L3", "scope cap", f"{scope_id} has a $0 cap"))
    for scope_id, total in per_scope.items():
        cap = store.scope[scope_id].max_spend_usd if scope_id in store.scope else None
        if cap is not None and total > cap + _TOL:
            out.append(fail("L3", "scope cap", f"{scope_id}: {total:g} allocated > scope cap {cap:g}"))
    shared = rc.shared_cap(req)
    if shared:
        total = sum(a["allocation_usd"] for a in ctx.cells["allocations_json"] if a["ad_variant_id"] in shared[0])
        if total > shared[1] + _TOL:
            out.append(fail("L3", "shared cap", f"{' + '.join(shared[0])}: {total:g} > shared cap {shared[1]:g}"))
    return out


def _gates(ctx: CaseCtx, found: dict) -> list[Finding]:
    """A funded pair needs a confirmed primary above zero and a confirmed secondary inside the inclusive limit."""
    req, out, closed = ctx.req, [], [r.lower() for r in rc.closed_regions(ctx.req)]
    for a in ctx.cells["allocations_json"]:
        key = (a["scope"]["scope_id"], a["ad_variant_id"])
        label = f"{key[1]} in {key[0]}"
        p = found.get(key)
        if p is None:
            out.append(fail("L3", "eligibility", f"{label} was not delivered in an eligible scope by as_of"))
        elif p.out_status != "confirmed" or not p.outcomes:
            out.append(fail("L3", "primary", f"{label} has no confirmed qualifying outcomes ({p.out_status}, {p.outcomes})"))
        elif p.sec_status != "confirmed":
            out.append(fail("L3", "secondary", f"{label}: the secondary is {p.sec_status}, not confirmed"))
        elif not rc.meets(p.rate, req.secondary_operator, req.secondary_limit_pct):
            out.append(fail("L3", "secondary", f"{label}: {p.rate:.2f}% breaks {req.secondary_operator} {req.secondary_limit_pct:g}%"))
        elif rc.min_outcomes(req) is not None and p.outcomes < rc.min_outcomes(req):
            out.append(fail("L3", "threshold", f"{label}: {p.outcomes} outcomes, the request needs {rc.min_outcomes(req)}"))
        if (ctx.store.scope[key[0]].region or "").lower() in closed:
            out.append(fail("L3", "closed region", f"{key[0]} is closed for this buy"))
    return out


def _modes(ctx: CaseCtx) -> list[Finding]:
    req, allocations, out = ctx.req, ctx.cells["allocations_json"], []
    if rc.is_single_block(req):
        if len(allocations) > 1:
            out.append(fail("L3", "single block", f"{len(allocations)} blocks booked, at most one is allowed"))
        for a in allocations:
            price = rc.limit_amount(rc.binding_limit(ctx.store, a["scope"]["scope_id"], a["ad_variant_id"], req.as_of))
            if price is None or abs(a["allocation_usd"] - price) > _TOL:
                out.append(fail("L3", "single block", f"{a['ad_variant_id']}: {a['allocation_usd']:g} is not the signed block price {price}"))
    if rc.is_bundle(req):
        legs = {(m[2], float(m[1])) for m in re.finditer(r"\$(\d+(?:\.\d+)?) on (?:[A-Z]\w+ )?(ad_\d+)", req.question)}
        for a in allocations:
            if (a["ad_variant_id"], float(a["allocation_usd"])) not in legs:
                out.append(fail("L3", "bundle", f"{a['ad_variant_id']} {a['allocation_usd']:g} is not a whole leg of a stated option"))
    return out


def _plausible_costs(ctx: CaseCtx) -> set[float]:
    """Test costs the question and the visible quotes support: 2 arms x media + one-time fee, or a quoted total."""
    req, texts = ctx.req, []
    for (scope_id, ad_id), _ in rc.pairs(ctx.store, req).items():
        row = rc.binding_limit(ctx.store, scope_id, ad_id, req.as_of)
        texts += [row.reason] if row else []
    arm = r"\$(\d+(?:\.\d+)?)(?: of media)?[ -](?:per|for each)[ -]arm|(?:for each|per) arm[^.]*?\$(\d+(?:\.\d+)?)"
    arms = {float(next(g for g in m.groups() if g)) for t in [req.question, *texts] for m in re.finditer(arm, t)}
    fees = {float(next(g for g in m.groups() if g)) for t in [req.question, *texts] for m in re.finditer(
        r"one-time\s+\$(\d+(?:\.\d+)?)|setup (?:fee )?is \$(\d+(?:\.\d+)?)", t)} or {0.0}
    totals = {float(m[1]) for t in texts for m in re.finditer(r"costs \$(\d+(?:\.\d+)?) total", t)}
    return {2 * a + f for a in arms for f in fees} | totals


def _test(ctx: CaseCtx, allocated: float) -> list[Finding]:
    out = []
    for i, c in enumerate(ctx.cells["comparisons_json"]):
        if "fits_budget" not in c:
            continue
        label, cost, available = f"comparisons[{i}]", c["estimated_cost_usd"], c["available_for_test_usd"]
        if abs(available - (ctx.req.budget_usd - allocated)) > _TOL:
            out.append(fail("L3", "test cost", f"{label}: available {available:g} is not budget minus the rollout"))
        if c["fits_budget"] != (cost <= available + 1e-9):
            out.append(fail("L3", "test cost", f"{label}: fits_budget {c['fits_budget']} but cost {cost:g} vs available {available:g}"))
        plausible = _plausible_costs(ctx)
        if not plausible:
            out.append(warn("L3", "test cost", f"{label}: no price in the question or quotes to verify {cost:g} against"))
        elif not any(abs(cost - p) <= _TOL for p in plausible):
            out.append(fail("L3", "test cost", f"{label}: cost {cost:g} does not follow from the stated prices {sorted(plausible)}"))
        if "fits_deadline" in c:
            out += _deadline_consistency(ctx, label, c)
    return out


def _deadline_consistency(ctx: CaseCtx, label: str, c: dict) -> list[Finding]:
    deadline = _deadline(ctx.req)
    if deadline is None:
        return [fail("L3", "test deadline", f"{label}: fits_deadline given, but the request states no date")]
    if "result_date" not in c:
        return [fail("L3", "test deadline", f"{label}: fits_deadline without a result_date")]
    in_time = date.fromisoformat(c["result_date"]) <= deadline
    short_sample = c.get("required_per_arm") is not None and c.get("available_per_arm") is not None \
        and c["required_per_arm"] > c["available_per_arm"]
    expected = in_time and not short_sample
    if c["fits_deadline"] != expected:
        return [fail("L3", "test deadline", f"{label}: fits_deadline {c['fits_deadline']}, result {c['result_date']} vs deadline {deadline}")]
    return []


def _optimality(ctx: CaseCtx, found: dict) -> list[Finding]:
    if rc.uses_unchecked_rule(ctx.req):
        return []
    mine = {k: round(v, 2) for k, v in rc.own_greedy(ctx.store, ctx.req, found).items()}
    theirs = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in ctx.cells["allocations_json"]}
    if mine == theirs:
        return []
    diff = {f"{ad}/{scope}": (theirs.get((scope, ad)), mine.get((scope, ad)))
            for scope, ad in sorted(set(mine) | set(theirs)) if theirs.get((scope, ad)) != mine.get((scope, ad))}
    return [warn("L3", "optimality", f"the plan differs from the evaluator's greedy plan (plan, greedy): {diff}")]


def check(ctx: CaseCtx) -> tuple[list[Finding], str]:
    found = rc.pairs(ctx.store, ctx.req)
    allocated = sum(a["allocation_usd"] for a in ctx.cells["allocations_json"])
    findings = (_budget(ctx, allocated) + _caps(ctx) + _gates(ctx, found) + _modes(ctx) + _test(ctx, allocated)
                + _optimality(ctx, found))
    unallocated = float(ctx.row["unallocated_budget_usd"])
    note = (f"${allocated:g} allocated + ${unallocated:g} unallocated = ${ctx.req.budget_usd:g}; "
            f"{len(ctx.cells['allocations_json'])} allocations within caps, limits and gates")
    return findings, note
