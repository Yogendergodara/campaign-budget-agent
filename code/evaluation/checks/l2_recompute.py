"""L2: re-compute every claim from the raw rows and compare: metrics, coverage, comparisons, creative, numbers in text."""
from __future__ import annotations

import math
import re

from evaluation import recompute as rc
from evaluation.checks.common import CaseCtx, Finding, fail, is_number, warn
from evaluation.checks.l1_evidence import cited_ids

_TOLERANCE = 0.01
_ID = re.compile(r"\b(?:ad|scope|delivery|case|campaign)_\d+\b|\b(?:ab-test|ad-limit|video-segment|outcome-report|secondary-report)_\d+\b")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CLOCK = re.compile(r"\d{1,2}:\d{2}(?:\.\d+)?")  # a timestamp such as 00:07.8 is not a measured number
_NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
_CHANGE_SIGNALS = (r"changed from .+? to ", r"Added an opening line|caption adds ", r"changed in both", r"also reports a CTA",
                   r"different advertised PDF edition", r"written in different languages", r"language from \w+ to ",
                   r"changed the presentation")
_NEGATION = re.compile(r"\b(?:not|no|nothing|cannot|never|without)\b|n't", re.I)


def clock(ms: int) -> str:
    minutes, seconds = divmod(ms / 1000, 60)
    return f"{int(minutes):02d}:{int(seconds):02d}" if ms % 1000 == 0 else f"{int(minutes):02d}:{seconds:04.1f}"


def credits_an_element(text: str) -> bool:
    """True if a sentence credits a result to a creative element (it says 'credit' without a negation in the sentence)."""
    return any(re.search("credit", s, re.I) and not _NEGATION.search(s) for s in re.split(r"(?<=[.!?;])\s+", text))


def _close(a, b) -> bool:
    return a is None and b is None or (a is not None and b is not None and abs(a - b) <= _TOLERANCE)


def _expected_status(p: rc.Pair, req) -> str:
    if p.out_status == "confirmed" and req.objective == "cost_per_outcome" and not p.outcomes:
        return "unavailable"
    return p.out_status


def _projected_ok(m: dict, p: rc.Pair, req, units: list[float], price: float | None) -> bool:
    if price is None or not p.outcomes or not p.spend:
        return False
    projection = price * p.outcomes / p.spend
    counts = {math.floor(projection), projection}
    value = m["primary"]["value"]
    if req.objective == "max_confirmed_outcomes":
        return any(_close(value, c) for c in counts)
    if req.objective == "cost_per_outcome":
        return any(c and _close(value, price / c) for c in counts)
    return any(_close(value, c * u - price) for c in counts for u in units)


def _primary(label: str, m: dict, p: rc.Pair, ctx: CaseCtx) -> list[Finding]:
    req, primary = ctx.req, m["primary"]
    if primary["name"] != req.objective:
        return [fail("L2", "objective", f"{label}: primary is {primary['name']}, the request optimizes {req.objective}")]
    units = rc.unit_values(ctx.store, req, p.ad_id, p.scope_id)
    if primary["status"] == "projected":
        price = rc.limit_amount(rc.binding_limit(ctx.store, p.scope_id, p.ad_id, req.as_of))
        ok = _projected_ok(m, p, req, units, price)
        return [] if ok else [fail("L2", "projected value", f"{label}: projected value {primary['value']} does not follow from price {price}, spend {p.spend} and outcomes {p.outcomes}")]
    if req.objective == "net_value" and not units and p.out_status == "confirmed":
        return [warn("L2", "net value", f"{label}: no unit value found to verify the net value")]
    expected = rc.primary_values(p, req, units)
    status = _expected_status(p, req)
    if primary["status"] != status:
        return [fail("L2", "status", f"{label}: primary status {primary['status']}, raw rows give {status}")]
    if status == "confirmed" and not any(_close(primary["value"], v) for v in expected):
        return [fail("L2", "primary value", f"{label}: primary {primary['value']} but the raw rows give {[round(v, 2) for v in expected]}")]
    return []


def _secondary(label: str, m: dict, p: rc.Pair, req) -> list[Finding]:
    sec, out = m["secondary"], []
    if sec["status"] != p.sec_status:
        return [fail("L2", "status", f"{label}: secondary status {sec['status']}, raw rows give {p.sec_status}")]
    if not _close(sec["value"], None if p.rate is None else round(p.rate, 2)):
        out.append(fail("L2", "secondary value", f"{label}: secondary {sec['value']} but the raw rows give {p.rate}"))
    if "numerator" in sec and (sec["numerator"], sec["denominator"]) != (p.num, p.den):
        out.append(fail("L2", "secondary value", f"{label}: counts {sec['numerator']}/{sec['denominator']} but raw rows give {p.num}/{p.den}"))
    expected_meets = None if p.rate is None else rc.meets(p.rate, req.secondary_operator, req.secondary_limit_pct)
    if sec["meets_limit"] != expected_meets:
        out.append(fail("L2", "limit check", f"{label}: meets_limit {sec['meets_limit']} but the raw rows give {expected_meets}"))
    if (sec["name"], sec["operator"], sec["limit"]) != (req.secondary_metric, req.secondary_operator, req.secondary_limit_pct):
        out.append(fail("L2", "limit check", f"{label}: name, operator or limit differ from the request"))
    return out


def _metrics(ctx: CaseCtx, found: dict) -> list[Finding]:
    out, listed = [], set()
    for i, m in enumerate(ctx.cells["decision_metrics_json"]):
        key = (m["scope"]["scope_id"], m["ad_variant_id"])
        listed.add(key)
        p = found.get(key)
        label = f"{key[1]} in {key[0]}"
        if p is None:
            out.append(fail("L2", "coverage", f"{label} is listed but was not delivered in an eligible scope by as_of"))
            continue
        if m.get("spend_usd") is not None and not _close(m["spend_usd"], p.spend):
            out.append(fail("L2", "spend", f"{label}: spend {m['spend_usd']} but the raw rows give {p.spend}"))
        if "qualifying_outcomes" in m and m["qualifying_outcomes"] != p.outcomes:
            out.append(fail("L2", "outcomes", f"{label}: outcomes {m['qualifying_outcomes']} but the raw rows give {p.outcomes}"))
        out += _primary(label, m, p, ctx) + _secondary(label, m, p, ctx.req)
    out += [fail("L2", "coverage", f"{ad} in {scope} was delivered in an eligible scope but is missing") for scope, ad in sorted(set(found) - listed)]
    return out


def _arm_facts(ctx: CaseCtx, comparison_id: str) -> list[float]:
    """Numbers an analyzed finding may use: each arm pooled over all its deliveries, and over the control's scope only."""
    rows = sorted(ctx.store.ab_by_comparison.get(comparison_id, []), key=lambda r: (r.arm_id, r.delivery_id))
    if not rows:
        return []
    control_scope = ctx.store.delivery[rows[0].delivery_id].scope_id
    numbers: list[float] = []
    for arm_id in sorted({r.arm_id for r in rows}):
        deliveries = [ctx.store.delivery[r.delivery_id] for r in rows if r.arm_id == arm_id]
        for subset in (deliveries, [d for d in deliveries if d.scope_id == control_scope]):
            if subset:
                p = rc.pool(ctx.store, ctx.req, subset[0].scope_id, subset[0].ad_id, subset)
                numbers += [p.spend, p.outcomes, p.num, p.den, p.rate, p.spend / p.outcomes if p.outcomes else None]
    return [n for n in numbers if n is not None]


def _numbers_in(text: str) -> list[float]:
    """Every number written in a text (ids, dates and timestamps removed)."""
    cleaned = _ID.sub(" ", _CLOCK.sub(" ", _DATE.sub(" ", text)))
    return [float(m.strip("$%").replace(",", "")) for m in _NUM.findall(cleaned)]


def _quoted_numbers(ctx: CaseCtx) -> list[float]:
    """Numbers the request itself states, and numbers in the text of the records the plan cites."""
    texts = [ctx.req.question]
    for source_id in cited_ids(ctx.cells):
        if source_id in ctx.index.limit:
            texts.append(ctx.index.limit[source_id].reason)
        elif source_id in ctx.store.ad:
            texts.append(ctx.store.ad[source_id].ad_copy or "")
    return [n for text in texts for n in _numbers_in(text)]


def _fact_numbers(ctx: CaseCtx, found: dict) -> list[float]:
    req, cells = ctx.req, ctx.cells
    allocated = [a["allocation_usd"] for a in cells["allocations_json"]]
    numbers = [req.budget_usd, req.secondary_limit_pct, req.outcome_value_usd, req.incentive_cost_usd, sum(allocated),
               req.budget_usd - sum(allocated), *allocated]
    for (scope_id, ad_id), p in found.items():
        units = rc.unit_values(ctx.store, req, ad_id, scope_id)
        numbers += [p.spend, p.outcomes, p.num, p.den, p.rate, *rc.primary_values(p, req, units), *units,
                    *(p.outcomes * u for u in units if p.outcomes is not None),  # the signed contribution of a net-value ad
                    ctx.store.scope[scope_id].max_spend_usd,
                    rc.limit_amount(rc.binding_limit(ctx.store, scope_id, ad_id, req.as_of))]
    for m in cells["decision_metrics_json"]:  # already checked against the raw rows by the metric checks above
        numbers += [m.get("spend_usd"), m["primary"]["value"], m["secondary"]["value"], m["secondary"].get("numerator"),
                    m["secondary"].get("denominator")]
    numbers += _quoted_numbers(ctx)
    for g in (g for d in found.values() for did in d.delivery_ids for g in ctx.store.segments_by_delivery.get(did, [])):
        if g.cta_clicks is not None and g.playbacks_at_start:
            numbers += [g.cta_clicks, g.playbacks_at_start, 100 * g.cta_clicks / g.playbacks_at_start]
    for c in cells["comparisons_json"]:
        numbers += [c.get(k) for k in ("estimated_cost_usd", "available_for_test_usd", "spare_usd", "shortfall_usd",
                                       "required_per_arm", "available_per_arm")]
        numbers += _arm_facts(ctx, c["comparison_id"]) if c.get("comparison_id") else []
    return [float(n) for n in numbers if is_number(n)]


def _claims(text: str) -> list[str]:
    cleaned = _ID.sub(" ", _CLOCK.sub(" ", _DATE.sub(" ", text)))
    return [m for m in _NUM.findall(cleaned) if m.startswith("$") or m.endswith("%") or "." in m]


def _supported(claim: str, facts: list[float]) -> bool:
    value = float(claim.strip("$%").replace(",", ""))
    places = len(claim.rstrip("%").split(".")[1]) if "." in claim else 0
    return any(round(f, places) == round(value, places) for f in facts)


def _texts(ctx: CaseCtx) -> dict[str, str]:
    cells = ctx.cells
    texts = {"rationale": ctx.row["rationale"]}
    texts |= {f"comparisons[{i}]": c.get("finding") or c.get("decision_rule") or "" for i, c in enumerate(cells["comparisons_json"])}
    texts |= {f"creative[{i}]": f"{c['proposed_change']} {c.get('reason', '')}" for i, c in enumerate(cells["creative_recommendations_json"])}
    return texts


def _comparisons(ctx: CaseCtx) -> list[Finding]:
    out = []
    for i, c in enumerate(ctx.cells["comparisons_json"]):
        if c["status"] != "analyzed":
            continue
        rows = ctx.store.ab_by_comparison.get(c["comparison_id"], [])
        if not rows:
            out.append(fail("L2", "comparison", f"comparisons[{i}]: {c['comparison_id']} does not exist"))
            continue
        if sorted(c["arms"]) != sorted({r.arm_id for r in rows}):
            out.append(fail("L2", "comparison", f"comparisons[{i}]: arms {c['arms']} differ from ab_tests"))
        signals = sum(bool(re.search(p, " ".join(r.changed_element for r in rows))) for p in _CHANGE_SIGNALS)
        if signals >= 2 and credits_an_element(c["finding"] + " " + ctx.row["rationale"]):
            out.append(fail("L2", "credit", f"comparisons[{i}]: credits an element, but the comparison changed {signals} things"))
    return out


def _creative(ctx: CaseCtx) -> list[Finding]:
    out = []
    for i, c in enumerate(ctx.cells["creative_recommendations_json"]):
        source, ref = c.get("source_id", ""), c.get("reference")
        if source.startswith("video-segment_") and ref:
            seg = ctx.index.segment.get(source)
            window = None if seg is None else f"{clock(seg.start_ms)}\u2013{clock(seg.end_ms)}"
            if window is None or not re.fullmatch(r"[\d:.\u2013]+", ref) or ref != window:
                out.append(fail("L2", "creative reference", f"creative[{i}]: reference {ref!r} is not the window of {source} ({window})"))
        elif source.startswith("ad-limit_") and ref:
            limit = ctx.index.limit.get(source)
            if limit is None or ref != limit.reason:
                out.append(fail("L2", "creative reference", f"creative[{i}]: reference is not the exact text of {source}"))
        elif source.startswith("ad_") and ref:
            copy = " ".join((ctx.store.ad[source].ad_copy or "").split()) if source in ctx.store.ad else ""
            if " ".join(ref.split()) not in copy:
                out.append(fail("L2", "creative reference", f"creative[{i}]: the quoted line is not in the copy of {source}"))
    return out


def _sub_questions(ctx: CaseCtx, found: dict) -> list[Finding]:
    """Deterministic: the computed answer must be written somewhere in the text (a soft check)."""
    text = " ".join(_texts(ctx).values())
    out = []
    if re.search(r"one cost-per-[\w-]+ figure", ctx.req.question):
        ads = {a["ad_variant_id"] for a in ctx.cells["allocations_json"]}
        for ad in sorted(ads):
            parts = [p for (_, a), p in found.items() if a == ad and p.outcomes]
            if len(parts) > 1:
                answer = f"${sum(p.spend for p in parts) / sum(p.outcomes for p in parts):.2f}"
                if answer not in text:
                    out.append(warn("L2", "sub-question", f"the pooled cost per outcome of {ad} ({answer}) is not stated"))
    return out


def check(ctx: CaseCtx) -> tuple[list[Finding], str]:
    found = rc.pairs(ctx.store, ctx.req)
    facts = _fact_numbers(ctx, found)
    findings = _metrics(ctx, found) + _comparisons(ctx) + _creative(ctx) + _sub_questions(ctx, found)
    for where, text in _texts(ctx).items():
        findings += [fail("L2", "text numbers", f"{where}: {claim} is not in the re-computed facts")
                     for claim in _claims(text) if not _supported(claim, facts)]
    note = (f"{len(ctx.cells['decision_metrics_json'])} metrics re-computed from {len(found)} raw (ad, scope) pairs, "
            f"within \u00b1{_TOLERANCE}")
    return findings, note
