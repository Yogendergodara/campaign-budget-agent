"""Assemble the 8 output columns, validate them against the contract, write the CSV."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from agent.allocator import AllocationResult, Step
from agent.comparisons import ABFinding, Proposal
from agent.limits import LimitDecision
from agent.metrics import primary_metric, usd
from agent.models import Candidate, Request, Scope
from agent.narrative import decision_rule, finding_text, proposal_arms, segment_reason

COLUMNS = (
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
)
_JSON_COLUMNS = tuple(c for c in COLUMNS if c.endswith("_json"))
_PRIMARY_UNIT = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}
_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
_NULL_STATUSES = {"pending", "unavailable"}  # every other status carries a number


def _dump(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 2)


def _money(x: float) -> int | float:
    x = round(x, 2)
    return int(x) if x == int(x) else x


def metrics_order(candidates: list[Candidate], steps: list[Step]) -> list[Candidate]:
    """A12: funded candidates in rank order, then the rest by scope and ad."""
    funded = {(s.scope_id, s.ad_id): i for i, s in enumerate(steps)}
    return sorted(candidates, key=lambda c: (
        funded.get((c.scope_id, c.ad_id), len(funded)), c.scope_id, c.ad_id))


def _allocation(step: Step) -> dict:
    return {"ad_variant_id": step.ad_id, "scope": {"scope_id": step.scope_id},
            "allocation_usd": _money(step.amount)}


def _decision_metric(c: Candidate, req: Request) -> dict:
    value, status = primary_metric(c, req)
    return {
        "ad_variant_id": c.ad_id,
        "scope": {"scope_id": c.scope_id},
        "spend_usd": _round(c.spend),
        "qualifying_outcomes": c.outcomes,
        "primary": {"name": req.objective, "value": _round(value),
                    "unit": _PRIMARY_UNIT[req.objective], "status": status},
        "secondary": {"name": req.secondary_metric, "value": _round(c.sec_rate_pct),
                      "unit": "percent", "status": c.sec_status, "numerator": c.sec_num,
                      "denominator": c.sec_den, "operator": req.secondary_operator,
                      "limit": req.secondary_limit_pct, "meets_limit": c.meets_limit},
    }


def evidence_refs(req: Request, scopes: dict[str, Scope], ordered: list[Candidate],
                  limits: dict[tuple[str, str], LimitDecision], extra: list[tuple[str, str]]) -> list[dict]:
    """A16: every id actually used, first-use order, no duplicates."""
    refs = [(req.case_id, f"{usd(req.budget_usd)} budget, {req.secondary_metric} "
                          f"{req.secondary_operator} {req.secondary_limit_pct:g}%, evidence cutoff {req.as_of}.")]
    for c in ordered:
        scope = scopes[c.scope_id]
        cap = "no spend cap" if scope.max_spend_usd is None else f"spend cap {usd(scope.max_spend_usd)}"
        refs.append((scope.scope_id, f"Eligible {scope.region or scope.country} placement for "
                                     f"{scope.audience}: {cap}."))
        refs += c.evidence
        limit = limits[(c.scope_id, c.ad_id)]
        if limit.limit_id:
            refs.append((limit.limit_id, f"{c.ad_id} spend limit in {c.scope_id}: {usd(limit.amount)}."))
    first_use: dict[str, str] = {}
    for source_id, detail in refs + extra:
        first_use.setdefault(source_id, detail)
    return [{"source_id": i, "detail": d} for i, d in first_use.items()]


def _plan_fields(p: Proposal) -> dict:
    """Cost and timing fields for a priced test (the request gave prices or a quote exists)."""
    plan = p.plan
    fields = {
        "estimated_cost_usd": _money(plan.estimated_cost_usd),
        "available_for_test_usd": _money(plan.available_for_test_usd),
        "fits_budget": plan.fits_budget,
    }
    if plan.fits_deadline is not None:
        fields["fits_deadline"] = plan.fits_deadline
    if plan.result_date:
        fields["result_date"] = plan.result_date.isoformat()
    gap = plan.available_for_test_usd - plan.estimated_cost_usd
    fields["spare_usd" if plan.fits_budget else "shortfall_usd"] = _money(abs(gap))
    if plan.required_per_arm is not None:
        fields["required_per_arm"] = plan.required_per_arm
    if plan.available_per_arm is not None:
        fields["available_per_arm"] = plan.available_per_arm
    if plan.option:
        fields["option"] = plan.option
    fields["feasibility"] = plan.why
    return fields


def comparison_objects(findings: list[ABFinding], proposal: Proposal | None, req: Request) -> list[dict]:
    analyzed = [{"status": "analyzed", "comparison_id": f.comparison_id, "arms": [a.arm_id for a in f.arms],
                 "varied": f.varied, "held_fixed": f.held_fixed, "finding": finding_text(f, req)} for f in findings]
    if proposal is None:
        return analyzed
    fixed = [x for x in ("audience", "placement", "offer", "CTA", "budget per arm") if x.lower() != proposal.element.lower()]
    proposed = {"status": "proposed", "comparison_id": None, "arms": proposal_arms(proposal),
                "varied": [proposal.element], "held_fixed": fixed, "decision_rule": decision_rule(req)}
    return analyzed + [proposed | (_plan_fields(proposal) if proposal.plan else {})]


def _clearance_object(note: dict) -> dict:
    """A creative requirement from a signed limit: cite the limit id and quote the requirement."""
    return {"ad_variant_id": note["ad_id"], "element": "creative requirement", "reference": note["requirement"],
            "proposed_change": f"Keep {note['ad_id']}'s creative within the requirement in {note['limit_id']}.",
            "reason": f"The signed limit {note['limit_id']} for {note['scope_id']} sets what the creative must show.",
            "source_id": note["limit_id"]}


def _peer_object(peer: dict) -> dict:
    """An idea taken from a peer creative: no base variant, and the peer's results are not used as a benchmark."""
    return {"ad_variant_id": None, "element": "peer creative idea", "reference": peer["reference"],
            "proposed_change": f"Test one detail of {peer['brand']}'s creative {peer['ad_id']} with the client's own audience and offer.",
            "reason": "The idea comes from the peer creative itself. Its performance is not used as a benchmark.",
            "source_id": peer["ad_id"]}


def creative_objects(proposal: Proposal | None, findings: list[ABFinding], clearance: list[dict],
                     peer: dict | None = None) -> list[dict]:
    """Recommendations for the proposed test and signed creative requirements. A peer idea is added only when
    there is nothing else to recommend. Empty fields are left out."""
    recs = _test_recommendation(proposal, findings) + [_clearance_object(n) for n in clearance]
    return recs or ([_peer_object(peer)] if peer else [])


def _test_recommendation(proposal: Proposal | None, findings: list[ABFinding]) -> list[dict]:
    if proposal is None:
        return []
    if proposal.segment:
        seg = proposal.segment
        change = f"Open the test cut on the {seg.window} shot, where viewers clicked most."
        reason, source, reference = segment_reason(seg, proposal.opening), seg.segment_report_id, seg.window
    else:
        change = (f"Test a revised {proposal.element} for {proposal.ad_id or 'the ad'} and change nothing else.")
        muddled = next((f for f in findings if not f.isolated), None)
        reason = (f"The completed comparison changed {len(muddled.varied)} element(s), so the {proposal.element} "
                  f"needs its own test." if muddled else f"The test is requested: {proposal.reason}.")
        source, reference = proposal.ad_id, proposal.reference
    rec = {"ad_variant_id": proposal.ad_id, "element": proposal.element, "reference": reference,
           "proposed_change": change, "reason": reason, "source_id": source}
    return [{k: v for k, v in rec.items() if v is not None or k == "ad_variant_id"}]


def comparison_evidence(findings: list[ABFinding], proposal: Proposal | None) -> list[tuple[str, str]]:
    """Source ids used for the comparisons, in first-use order."""
    refs = []
    for f in findings:
        refs.append((f.comparison_id, f"A/B comparison, varied: {'; '.join(f.varied)}."))
        refs += [e for a in f.arms for e in a.candidate.evidence]
    if proposal and proposal.segment:
        refs.append((proposal.segment.segment_report_id, segment_reason(proposal.segment, None)))
        if proposal.opening:
            refs.append((proposal.opening.segment_report_id, f"Opening segment: {proposal.opening.per_100:.2f} CTA clicks per 100."))
    if proposal and proposal.terms_limit_id and proposal.plan:
        refs.append((proposal.terms_limit_id, f"Test terms: {proposal.plan.why}"))
    return refs


def assemble_row(req: Request, result: AllocationResult, ordered: list[Candidate], evidence: list[dict],
                 rationale: str, creative: list[dict], comparisons: list[dict]) -> dict[str, str]:
    allocations = sorted(result.steps, key=lambda s: (s.ad_id, s.scope_id))
    return {
        "case_id": req.case_id,
        "allocations_json": _dump([_allocation(s) for s in allocations]),
        "unallocated_budget_usd": _dump(_money(result.unallocated)),
        "decision_metrics_json": _dump([_decision_metric(c, req) for c in ordered]),
        "creative_recommendations_json": _dump(creative),
        "comparisons_json": _dump(comparisons),
        "evidence_refs_json": _dump(evidence),
        "rationale": rationale,
    }


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _check_value(label: str, block: dict) -> list[str]:
    value, status = block.get("value"), block.get("status")
    if status not in _STATUSES:
        return [f"{label}: bad status {status!r}"]
    if (status in _NULL_STATUSES) != (value is None):
        return [f"{label}: value {value!r} does not fit status {status}"]
    if value is not None and (not _is_number(value) or value != round(value, 2)):
        return [f"{label}: value {value!r} is not a number rounded to 2 places"]
    return []


def _check_metric(i: int, m: dict) -> list[str]:
    label = f"decision_metrics[{i}]"
    problems = _check_value(f"{label}.primary", m["primary"]) + _check_value(f"{label}.secondary", m["secondary"])
    sec = m["secondary"]
    if sec["operator"] not in ("<=", ">=") or not _is_number(sec["limit"]):
        problems.append(f"{label}.secondary: bad operator or limit")
    if (sec["status"] == "confirmed") != isinstance(sec["meets_limit"], bool):
        problems.append(f"{label}.secondary: meets_limit {sec['meets_limit']!r} does not fit status")
    return problems


def _is_str_list(x) -> bool:
    return isinstance(x, list) and all(isinstance(i, str) and i for i in x)


def _check_comparison(i: int, c: dict) -> list[str]:
    label, problems = f"comparisons[{i}]", []
    if c["status"] not in ("analyzed", "proposed"):
        problems.append(f"{label}: bad status {c['status']!r}")
    elif (c["status"] == "analyzed") != isinstance(c["comparison_id"], str):
        problems.append(f"{label}: comparison_id {c['comparison_id']!r} does not fit status {c['status']}")
    problems += [f"{label}.{k}: not a list of strings" for k in ("arms", "varied", "held_fixed") if not _is_str_list(c[k])]
    if not (c.get("finding") or c.get("decision_rule")):
        problems.append(f"{label}: no finding or decision_rule")
    if "fits_budget" in c and not (isinstance(c["fits_budget"], bool) and _is_number(c["estimated_cost_usd"])
                                   and _is_number(c["available_for_test_usd"])):
        problems.append(f"{label}: bad test cost fields")
    return problems


def _check_creative(i: int, c: dict) -> list[str]:
    if not c["element"] or not c["proposed_change"] or not isinstance(c["ad_variant_id"], (str, type(None))):
        return [f"creative_recommendations[{i}]: needs an element, a proposed_change and an ad id or null"]
    return []


def validate_row(row: dict[str, str], budget: float) -> list[str]:
    """Return every contract violation found (empty list = valid)."""
    if tuple(row) != COLUMNS:
        return [f"columns {tuple(row)} differ from the contract"]
    problems = []
    cells = {}
    for column in _JSON_COLUMNS:
        try:
            cells[column] = json.loads(row[column])
        except json.JSONDecodeError as exc:
            return [f"{column}: invalid JSON ({exc})"]
        if not isinstance(cells[column], list):
            problems.append(f"{column}: not an array")
    unallocated = json.loads(row["unallocated_budget_usd"])
    allocations = cells["allocations_json"]
    try:
        allocated = sum(a["allocation_usd"] for a in allocations)
        problems += [f"allocations[{i}]: bad amount" for i, a in enumerate(allocations)
                     if not _is_number(a["allocation_usd"]) or a["allocation_usd"] <= 0]
        problems += [f"allocations[{i}]: no scope_id" for i, a in enumerate(allocations)
                     if not a["ad_variant_id"] or not a["scope"]["scope_id"]]
        for i, m in enumerate(cells["decision_metrics_json"]):
            problems += _check_metric(i, m)
        for i, c in enumerate(cells["comparisons_json"]):
            problems += _check_comparison(i, c)
        for i, c in enumerate(cells["creative_recommendations_json"]):
            problems += _check_creative(i, c)
        problems += [f"evidence_refs[{i}]: missing source_id or detail"
                     for i, e in enumerate(cells["evidence_refs_json"]) if not e["source_id"] or not e["detail"]]
    except (KeyError, TypeError) as exc:
        problems.append(f"malformed object: {exc!r}")
        return problems
    if not _is_number(unallocated) or unallocated < 0 or abs(allocated + unallocated - budget) > 1e-6:
        problems.append(f"allocations {allocated} + unallocated {unallocated} != budget {budget}")
    if not row["case_id"] or not row["rationale"].strip():
        problems.append("empty case_id or rationale")
    return problems


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)
