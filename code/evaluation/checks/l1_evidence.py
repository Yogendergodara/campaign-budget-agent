"""L1: every id the plan cites exists, was reported by as_of, and belongs to this case."""
from __future__ import annotations

import re

from evaluation.checks.common import CaseCtx, Finding, fail, warn

_KIND = re.compile(r"^(case_\d+|scope_\d+|delivery_\d+|ad_\d+|outcome-report_\d+|secondary-report_\d+|ad-limit_\d+"
                   r"|ab-test_\d+|video-segment_\d+)$")
_NEEDED_TOOLS = ("get_case_scopes", "get_deliveries", "get_outcomes", "get_secondary")


def cited_ids(cells: dict) -> list[str]:
    ids = [e["source_id"] for e in cells["evidence_refs_json"]]
    ids += [c["comparison_id"] for c in cells["comparisons_json"] if c.get("comparison_id")]
    ids += [c["source_id"] for c in cells["creative_recommendations_json"] if c.get("source_id")]
    for item in cells["allocations_json"] + cells["decision_metrics_json"]:
        ids += [item["ad_variant_id"], item["scope"]["scope_id"]]
    return list(dict.fromkeys(ids))


def _check_id(ctx: CaseCtx, source_id: str, scopes: set[str]) -> list[Finding]:
    req, store, index = ctx.req, ctx.store, ctx.index
    if not _KIND.match(source_id):
        return [fail("L1", "unknown id", f"{source_id} is not a known kind of record id")]
    kind = re.match(r"([a-z-]+)_\d+$", source_id).group(1)
    problems: list[Finding] = []

    def outside(scope_id: str, what: str) -> None:
        scope = store.scope.get(scope_id)
        if scope is not None and scope.case_id is None:
            problems.append(warn("L1", "peer scope", f"{source_id}: {what} is in peer scope {scope_id}"))
        elif scope_id not in scopes:
            problems.append(fail("L1", "other case", f"{source_id}: {what} is in {scope_id}, not a scope of {ctx.case_id}"))

    if kind == "case":
        return [] if source_id == ctx.case_id else [fail("L1", "other case", f"cites {source_id}, not this case")]
    if kind == "ad":
        ad = store.ad.get(source_id)
        if ad is None:
            return [fail("L1", "missing id", f"{source_id} does not exist")]
        return [] if ad.campaign_id == req.campaign_id else [fail("L1", "other case", f"{source_id} belongs to {ad.campaign_id}")]
    if kind == "scope":
        if source_id not in store.scope:
            return [fail("L1", "missing id", f"{source_id} does not exist")]
        outside(source_id, "the scope")
        return problems
    rows = {"delivery": store.delivery, "outcome-report": index.outcome, "secondary-report": index.secondary,
            "ad-limit": index.limit, "video-segment": index.segment}
    if kind == "ab-test":
        arms = store.ab_by_comparison.get(source_id)
        if not arms:
            return [fail("L1", "missing id", f"{source_id} does not exist")]
        late = [a.reported_on for a in arms if a.reported_on > req.as_of]
        if late:
            problems.append(fail("L1", "future evidence", f"{source_id} was reported on {late[0]}, after {req.as_of}"))
        for a in arms:
            outside(store.delivery[a.delivery_id].scope_id, f"arm {a.arm_id}")
        return problems
    row = rows[kind].get(source_id)
    if row is None:
        return [fail("L1", "missing id", f"{source_id} does not exist")]
    date_field = "delivery_date" if kind == "delivery" else "reported_on"
    if getattr(row, date_field) > req.as_of:
        problems.append(fail("L1", "future evidence", f"{source_id} is dated {getattr(row, date_field)}, after {req.as_of}"))
    if kind == "ad-limit" and row.effective_on > req.as_of:
        problems.append(fail("L1", "future evidence", f"{source_id} is only effective on {row.effective_on}, after {req.as_of}"))
    scope_id = row.scope_id if kind in ("delivery", "ad-limit") else ctx.index.scope_of_delivery[row.delivery_id]
    outside(scope_id, "the record")
    if kind == "outcome-report" and row.event != req.success_event:
        problems.append(fail("L1", "wrong metric", f"{source_id} is event {row.event}, the request counts {req.success_event}"))
    if kind == "secondary-report" and row.metric != req.secondary_metric:
        problems.append(fail("L1", "wrong metric", f"{source_id} is metric {row.metric}, the request limits {req.secondary_metric}"))
    return problems


def _claim_events(ctx: CaseCtx) -> set[str]:
    """Funnel events may be looked up to check a claim ('the deck credits', 'ranks ads by installs'), never to decide."""
    if not re.search(r"deck credits|final result disagree|ranks? (?:ads )?by|volume leader|install leader", ctx.req.question):
        return set()
    return {o.event for s in ctx.store.scopes_by_case.get(ctx.case_id, []) for d in ctx.store.deliveries_by_scope.get(s.scope_id, [])
            for o in ctx.store.outcomes_by_delivery.get(d.delivery_id, []) if o.stage == "funnel"}


def _retrieval(ctx: CaseCtx) -> list[Finding]:
    """The trace must show the tools ran, with the request's event and metric, for every allocated (ad, scope)."""
    if ctx.trace is None:
        return [warn("L1", "trace", "no trace file, so retrieval could not be checked")]
    calls = ctx.trace.get("tool_calls", [])
    out = [fail("L1", "retrieval", f"the trace has no {tool} call") for tool in _NEEDED_TOOLS
           if not any(c["tool"] == tool for c in calls)]
    allowed = {ctx.req.success_event} | _claim_events(ctx)
    out += [fail("L1", "wrong metric", f"get_outcomes used event {c['args']['event']!r}") for c in calls
            if c["tool"] == "get_outcomes" and c["args"]["event"] not in allowed][:1]
    out += [fail("L1", "wrong metric", f"get_secondary used metric {c['args']['metric']!r}") for c in calls
            if c["tool"] == "get_secondary" and c["args"]["metric"] != ctx.req.secondary_metric][:1]
    looked_up = {c["args"]["delivery_id"] for c in calls if c["tool"] == "get_outcomes"}
    for a in ctx.cells["allocations_json"]:
        scope_id, ad_id = a["scope"]["scope_id"], a["ad_variant_id"]
        mine = {d.delivery_id for d in ctx.store.deliveries_by_scope.get(scope_id, []) if d.ad_id == ad_id}
        if mine and not mine & looked_up:
            out.append(fail("L1", "retrieval", f"no outcome lookup for allocated {ad_id} in {scope_id}"))
    return out


def check(ctx: CaseCtx) -> tuple[list[Finding], str]:
    scopes = {s.scope_id for s in ctx.store.scopes_by_case.get(ctx.case_id, [])}
    ids = cited_ids(ctx.cells)
    findings = [f for source_id in ids for f in _check_id(ctx, source_id, scopes)] + _retrieval(ctx)
    calls = len(ctx.trace["tool_calls"]) if ctx.trace else 0
    return findings, f"{len(ids)} cited ids exist, are dated by {ctx.req.as_of} and belong to the case; {calls} tool calls in the trace"
