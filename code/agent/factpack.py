"""T51 fact pack: everything the narrative LLM may quote, as plain JSON. Numbers and ids outside it are rejected."""
from __future__ import annotations

import re

from agent.media import MediaDescription
from agent.metrics import primary_metric
from agent.models import Ad, Candidate, Request
from agent.spec import QuestionSpec

_MEDIA_ELEMENTS = {"opening shot", "image", "video"}
_BRIEF_CHARS = 700
_MAX_FILES_PER_CASE = 3


def clearance_notes(plan) -> list[dict]:
    """creative_rule limits that bind a funded (or the proposed) ad: the exact requirement text and its limit id."""
    ads = {s.ad_id for s in plan.result.steps} or ({plan.proposal.ad_id} if plan.proposal else set())
    notes = []
    for (scope_id, ad_id), limit in sorted(plan.limits.items()):
        if limit.kind == "creative_rule" and ad_id in ads and limit.reason:
            notes.append({"limit_id": limit.limit_id, "ad_id": ad_id, "scope_id": scope_id, "requirement": limit.reason})
    return notes


def peer_ads(store, req: Request, spec: QuestionSpec) -> list[Ad]:
    """The peer creative a question refers to: the reference delivery's ad, else the brand it names, else the campaign's."""
    if spec.reference_delivery_id and spec.reference_delivery_id in store.delivery:
        ad = store.ad[store.delivery[spec.reference_delivery_id].ad_id]
        if ad.ad_source == "peer":
            return [ad]
    peers = [a for a in store.ad.values() if a.ad_source == "peer" and a.campaign_id == req.campaign_id]
    named = [a for a in peers if a.brand.lower() in req.question.lower()]
    return named or peers


def peer_note(store, req: Request, spec: QuestionSpec) -> dict | None:
    """The peer creative to borrow an idea from: its first copy line is the reference the idea is cited to."""
    ads = peer_ads(store, req, spec) if spec.peer_idea else []
    if not ads:
        return None
    ad = ads[0]
    line = re.split(r"(?<=[.?!])\s+", (ad.ad_copy or "").strip())[0]
    return {"ad_id": ad.ad_id, "brand": ad.brand, "reference": line or None}


def ads_to_describe(store, req: Request, spec: QuestionSpec, plan, clearance: list[dict]) -> list[Ad]:
    """The ads whose media a creative-related case needs described, one per media file, at most three."""
    wanted: list[str] = []
    if plan.proposal and (plan.proposal.element in _MEDIA_ELEMENTS or plan.proposal.segment):
        wanted.append(plan.proposal.ad_id)
    if any(not f.isolated or f.varied[0].startswith(("served video window", "media", "presentation"))
           for f in plan.findings):
        wanted += [a.ad_id for f in plan.findings for a in f.arms]
    wanted += [n["ad_id"] for n in clearance]
    ads = [store.ad[a] for a in wanted if a] + (peer_ads(store, req, spec) if spec.peer_idea else [])
    unique = {ad.media_path: ad for ad in reversed(ads) if ad.media_path}
    return list(reversed(list(unique.values())))[:_MAX_FILES_PER_CASE]


def _candidate(c: Candidate, req: Request, store, funded: dict, limited_by: dict) -> dict:
    """One placement. Flat keys, ids once, and only the fields that have a value."""
    value, status = primary_metric(c, req)
    scope = store.scope[c.scope_id]
    row = {"ad": c.ad_id, "scope": c.scope_id, "market": scope.region or scope.country, "spend": round(c.spend, 2),
           "outcomes": c.outcomes, "primary": None if value is None else round(value, 2),
           "primary_status": None if status == "confirmed" else status,
           "secondary_pct": None if c.sec_rate_pct is None else round(c.sec_rate_pct, 2),
           "secondary_count": None if c.sec_num is None else f"{c.sec_num}/{c.sec_den}",
           "secondary_status": None if c.sec_status == "confirmed" else c.sec_status, "meets_limit": c.meets_limit,
           "funded_usd": funded.get((c.scope_id, c.ad_id)), "limited_by": limited_by.get((c.scope_id, c.ad_id)),
           "not_funded_because": c.excluded_reason}
    if c.net_per_outcome is not None and c.outcomes is not None:  # net value: state what the model would otherwise derive
        row |= {"unit_value": round(c.net_per_outcome, 2), "contribution": round(c.outcomes * c.net_per_outcome, 2)}
    return {k: v for k, v in row.items() if v is not None}


# spec fields that change what a plan means, so the narrative must see them (only when they differ from the default)
_RULE_FIELDS = {"allocation_mode", "shared_cap", "min_confirmed_outcomes", "excluded_regions", "required_creative",
                "followup_if_zero_ad", "secondary_snapshot"}
_ANALYZED_KEYS = ("status", "comparison_id", "varied", "finding")
_PROPOSED_KEYS = ("status", "arms", "varied", "estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline",
                  "spare_usd", "shortfall_usd", "result_date", "required_per_arm", "available_per_arm", "feasibility",
                  "decision_rule")


def _comparison(index: int, c: dict, findings: dict) -> dict:
    """What the narrative needs of a comparison, with the index its text must carry."""
    slim = {"index": index} | {k: c[k] for k in (_ANALYZED_KEYS if c["status"] == "analyzed" else _PROPOSED_KEYS) if k in c}
    if c["status"] == "analyzed":
        f = findings[c["comparison_id"]]
        slim |= {"isolated": f.isolated, "winner": f.winner, "credit": f.credit}
    return slim


def yes_no_question(question: str) -> bool:
    """True when the request opens with a yes/no question: the rationale must then start with Yes or No."""
    first = re.split(r"(?<=[.?!])\s+", question.strip())[0]
    return bool(re.match(r"(?:Can|Could|Should|Is|Are|Does|Do|Will|Would)\b", first)) and first.endswith("?")


def build_fact_pack(store, req: Request, spec: QuestionSpec, plan, ordered: list[Candidate], comparisons: list[dict],
                    creative: list[dict], clearance: list[dict], media: dict[str, MediaDescription]) -> dict:
    """Everything the narrative may quote, compactly: the model sees nothing it does not need."""
    funded = {(s.scope_id, s.ad_id): s.amount for s in plan.result.steps}
    limited_by = {(s.scope_id, s.ad_id): s.binding for s in plan.result.steps}
    findings = {f.comparison_id: f for f in plan.findings}
    peers = [{"ad": a.ad_id, "brand": a.brand, "copy": a.ad_copy, "cta": a.cta} for a in peer_ads(store, req, spec)] \
        if spec.peer_idea else []
    pack = {
        "case": {"question": req.question, "as_of": req.as_of.isoformat(), "deadline": req.decision_deadline.isoformat(),
                 "budget_usd": req.budget_usd, "objective": req.objective, "event": req.success_event,
                 "secondary": f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}%"}
        | ({"answer_starts_with": "Yes or No"} if yes_no_question(req.question) else {}),
        "rules": spec.model_dump(mode="json", exclude_defaults=True, include=_RULE_FIELDS),
        "funded_usd": req.budget_usd - plan.result.unallocated, "unallocated_usd": plan.result.unallocated,
        "candidates": [_candidate(c, req, store, funded, limited_by) for c in ordered],
        "comparisons": [_comparison(i, c, findings) for i, c in enumerate(comparisons)],
        "creative": [{"index": i} | {k: v for k, v in c.items()
                                     if k in ("ad_variant_id", "element", "reference", "reason", "source_id")}
                     for i, c in enumerate(creative)],
        "clearance": clearance,
        "media": {ad_id: d.model_dump() for ad_id, d in media.items()},
        "peer_ads": peers,
        "answers": plan.facts,
    }
    # comparisons and creative are always listed, even when empty: without them the model invents an entry
    return {k: v for k, v in pack.items() if k in ("comparisons", "creative") or v not in ([], {}, None)}
