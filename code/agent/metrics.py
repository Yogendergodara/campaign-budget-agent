"""A2 candidate building, A3 formulas and the A4 funding gate."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from agent.limits import LimitDecision
from agent.models import Candidate, Delivery, OutcomeView, Request, SecondaryView, Status
from agent.spec import QuestionSpec
from agent.store import Store
from agent.tools import get_case_scopes, get_deliveries, get_outcomes, get_secondary

_TOLERANCE = 1e-9


def usd(amount: float) -> str:
    return f"${amount:,.0f}" if amount == int(amount) else f"${amount:,.2f}"


def meets(rate: float, operator: str, limit: float) -> bool:
    """Inclusive limit check on the unrounded rate."""
    return rate <= limit + _TOLERANCE if operator == "<=" else rate >= limit - _TOLERANCE


def _pooled_status(statuses: list[Status]) -> Status:
    for status in ("pending", "unavailable"):
        if status in statuses:
            return status
    return "confirmed"


def unit_value(req: Request, spec: QuestionSpec, limit: LimitDecision, ad_id: str) -> float | None:
    """Value per qualifying outcome net of incentive. Priority: question > signed finance terms > request."""
    for value in (spec.per_ad_value_usd.get(ad_id), limit.unit_value_usd, req.outcome_value_usd):
        if value is not None:
            return value - (req.incentive_cost_usd or 0.0)
    return None


def primary_metric(c: Candidate, req: Request) -> tuple[float | None, Status]:
    """The objective's value for a candidate: CPO, net contribution or outcomes (projected for a block)."""
    if c.primary_status != "confirmed":
        return None, c.primary_status
    if c.projected is not None:
        return _block_metric(c, req)
    if req.objective == "max_confirmed_outcomes":
        return float(c.outcomes), "confirmed"
    if req.objective == "net_value":
        net = c.net_per_outcome
        return (None, "unavailable") if net is None else (c.outcomes * net - c.spend, "confirmed")
    return (None, "unavailable") if not c.outcomes else (c.spend / c.outcomes, "confirmed")


def _block_metric(c: Candidate, req: Request) -> tuple[float | None, Status]:
    if req.objective == "net_value":
        net = c.net_per_outcome
        return (None, "unavailable") if net is None else (c.projected * net - c.block_price, "projected")
    if req.objective == "cost_per_outcome":
        return (None, "unavailable") if not c.projected else (c.block_price / c.projected, "projected")
    return float(c.projected), "projected"


def project_block(c: Candidate, price: float, floor: bool) -> None:
    """A7: outcomes the signed block would buy = price x historical outcomes per historical ad dollar."""
    c.block_price = price
    projection = price * c.outcomes / c.spend
    c.projected = math.floor(projection) if floor else projection


def rank_score(c: Candidate, req: Request) -> float | None:
    """CPO ascending, net per dollar descending, outcomes per dollar descending (as a low-first key)."""
    value, status = primary_metric(c, req)
    if status != "confirmed" or c.spend <= 0:
        return None
    if req.objective == "cost_per_outcome":
        return value
    return -(value / c.spend) if req.objective == "net_value" else -(c.outcomes / c.spend)


def prepare(c: Candidate, req: Request, spec: QuestionSpec, limit: LimitDecision) -> None:
    """Attach the unit value (net_value only) and the rank score once the binding limit is known."""
    if req.objective == "net_value":
        c.net_per_outcome = unit_value(req, spec, limit, c.ad_id)
    c.score = rank_score(c, req)


def _delivery_evidence(d: Delivery, o: OutcomeView, s: SecondaryView, req: Request) -> list[tuple[str, str]]:
    evidence = [(d.delivery_id, f"{d.ad_id} delivery on {d.delivery_date}: {usd(d.spend_usd)} spent, "
                                f"{d.impressions:,} impressions, {d.clicks:,} clicks.")]
    if o.report_id:
        count = "pending" if o.value is None else str(o.value)
        evidence.append((o.report_id, f"{d.ad_id} qualifying outcomes in {d.scope_id}: {count}."))
    if s.report_id:
        count = "pending" if s.numerator is None else f"{s.numerator} of {s.denominator}"
        evidence.append((s.report_id, f"{d.ad_id} {req.secondary_metric} in {d.scope_id}: {count}."))
    return evidence


def pool_candidate(store: Store, req: Request, scope_id: str, ad_id: str, deliveries: list[Delivery],
                   settled: bool = False) -> Candidate:
    """Sum spend, outcomes and secondary parts over the deliveries. Rates are never averaged."""
    outcomes = [get_outcomes(store, d.delivery_id, req.success_event, req.as_of) for d in deliveries]
    secondaries = [get_secondary(store, d.delivery_id, req.secondary_metric, req.as_of, settled)
                   for d in deliveries]
    primary_status = _pooled_status([o.status for o in outcomes])
    sec_status = _pooled_status([s.status for s in secondaries])
    total = sum(o.value for o in outcomes) if primary_status == "confirmed" else None
    num = sum(s.numerator for s in secondaries) if sec_status == "confirmed" else None
    den = sum(s.denominator for s in secondaries) if sec_status == "confirmed" else None
    if sec_status == "confirmed" and den == 0:
        sec_status = "unavailable"
    rate = 100 * num / den if sec_status == "confirmed" else None
    candidate = Candidate(
        ad_id=ad_id, scope_id=scope_id, delivery_ids=[d.delivery_id for d in deliveries],
        spend=sum(d.spend_usd for d in deliveries), outcomes=total, primary_status=primary_status,
        sec_num=num, sec_den=den, sec_status=sec_status, sec_rate_pct=rate,
        meets_limit=None if rate is None else meets(rate, req.secondary_operator, req.secondary_limit_pct),
        score=None,
        evidence=[e for d, o, s in zip(deliveries, outcomes, secondaries)
                  for e in _delivery_evidence(d, o, s, req)],
    )
    return candidate


def build_candidates(store: Store, req: Request, settled: bool = False) -> list[Candidate]:
    """One candidate per (ad, scope) delivered in an eligible scope of the case."""
    candidates = []
    for scope in get_case_scopes(store, req.case_id):
        if scope.eligible != 1:
            continue
        by_ad: dict[str, list[Delivery]] = {}
        for d in get_deliveries(store, [scope.scope_id], req.as_of):
            by_ad.setdefault(d.ad_id, []).append(d)
        candidates += [pool_candidate(store, req, scope.scope_id, ad, ds, settled) for ad, ds in by_ad.items()]
    return candidates


def gate(c: Candidate, req: Request, scope_cap: float | None, ad_cap: float | None,
         min_outcomes: int | None = None) -> str | None:
    """None if the candidate may be funded, otherwise the first failing reason."""
    if scope_cap is not None and scope_cap <= 0:
        return "scope cap is $0"
    if ad_cap is not None and ad_cap <= 0:
        return "ad limit is $0"
    if c.primary_status != "confirmed":
        return f"primary outcomes {c.primary_status}"
    if not c.outcomes:
        return "no qualifying outcomes"
    if min_outcomes is not None and c.outcomes < min_outcomes:
        return f"unproven: {c.outcomes} confirmed outcomes, needs at least {min_outcomes}"
    if c.score is None:
        return "primary value unavailable"
    if c.sec_status != "confirmed":
        return f"secondary {c.sec_status}"
    if not c.meets_limit:
        return f"secondary {c.sec_rate_pct:.2f}% misses {req.secondary_operator} {req.secondary_limit_pct:g}%"
    return None


@dataclass(frozen=True)
class ClaimLeader:
    scope_id: str
    ad_id: str
    claim_event: str
    claim_count: int
    funded: bool
    reason: str  # why the leader is or is not the funded choice


@dataclass(frozen=True)
class PooledMetric:
    ad_id: str
    scope_ids: list[str]
    spend: float
    outcomes: int
    cost_per_outcome: float


def _stem(word: str) -> str:
    return re.sub(r"(?:ing|ed|es|s)$", "", word) if len(word) > 4 else word


def tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", text.lower())}


def resolve_claim_event(events: set[str], phrase: str) -> str | None:
    """The funnel event whose name shares the most words with the claim phrase (None if no word is shared)."""
    wanted = tokens(phrase)
    best = max(sorted(events), key=lambda e: len(wanted & tokens(e)), default=None)
    return best if best and wanted & tokens(best) else None


def _claim_counts(store: Store, req: Request, phrase: str) -> tuple[str | None, dict[tuple[str, str], int]]:
    """Claim-event totals per (scope, ad) over every scope of the case, eligible or not."""
    scopes = [s.scope_id for s in get_case_scopes(store, req.case_id)]
    deliveries = get_deliveries(store, scopes, req.as_of)
    funnel = {o.event for d in deliveries for o in store.outcomes_by_delivery.get(d.delivery_id, ())
              if o.stage == "funnel"}
    event = resolve_claim_event(funnel, phrase)
    totals: dict[tuple[str, str], int] = {}
    for d in deliveries if event else ():
        value = get_outcomes(store, d.delivery_id, event, req.as_of).value or 0
        totals[(d.scope_id, d.ad_id)] = totals.get((d.scope_id, d.ad_id), 0) + value
    return event, totals


def _why_not_funded(c: Candidate | None, scope_id: str, funded_here: list[Candidate], req: Request) -> str:
    """A13: the first failing reason, in order: scope ineligible, gate (secondary/caps), then rank."""
    if c is None:
        return "scope is not eligible for this case"
    if c.excluded_reason:
        return c.excluded_reason
    winner = min(funded_here, key=lambda x: x.score, default=None)
    if winner is None:
        return "fundable, but the caps and budget left nothing for it"
    mine, theirs = primary_metric(c, req)[0], primary_metric(winner, req)[0]
    return f"ranked behind {winner.ad_id} on {req.objective} ({mine:.2f} vs {theirs:.2f})"


def claimed_winner(store: Store, req: Request, candidates: list[Candidate], funded: set[tuple[str, str]],
                   phrase: str) -> list[ClaimLeader]:
    """A13: for each scope, the ad that leads on the claimed metric, and why it is or is not funded."""
    event, totals = _claim_counts(store, req, phrase)
    by_key = {(c.scope_id, c.ad_id): c for c in candidates}
    leaders = []
    for scope_id in sorted({s for s, _ in totals}):
        ad_id = min((a for s, a in totals if s == scope_id), key=lambda a: (-totals[(scope_id, a)], a))
        c = by_key.get((scope_id, ad_id))
        is_funded = (scope_id, ad_id) in funded
        funded_here = [x for x in candidates if x.scope_id == scope_id and (x.scope_id, x.ad_id) in funded]
        reason = "funded" if is_funded else _why_not_funded(c, scope_id, funded_here, req)
        leaders.append(ClaimLeader(scope_id, ad_id, event, totals[(scope_id, ad_id)], is_funded, reason))
    return leaders


def pooled_metrics(candidates: list[Candidate], funded_ads: set[str]) -> list[PooledMetric]:
    """A3: one cost per outcome per funded ad across its eligible scopes (sum spend / sum outcomes)."""
    pooled = []
    for ad_id in sorted(funded_ads):
        parts = [c for c in candidates if c.ad_id == ad_id]
        if len(parts) < 2 or any(c.primary_status != "confirmed" or not c.outcomes for c in parts):
            continue
        spend, outcomes = sum(c.spend for c in parts), sum(c.outcomes for c in parts)
        pooled.append(PooledMetric(ad_id, [c.scope_id for c in parts], spend, outcomes, spend / outcomes))
    return pooled
