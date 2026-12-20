"""A9 A/B analysis, A10 test planning, A11 video segments, A14 benchmark and A15 creative match."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields, replace
from datetime import date, timedelta

from agent.allocator import AllocationResult
from agent.limits import LimitDecision
from agent.metrics import pool_candidate, prepare, primary_metric, tokens, usd
from agent.models import Ad, Candidate, Request, TestTerms
from agent.spec import QuestionSpec
from agent.store import Store, latest_outcome, latest_secondary
from agent.tools import get_ab_test, get_video_segments

_STOPWORDS = {"the", "a", "an", "and", "or", "of", "to", "for", "with", "use", "creative", "copy", "visual"}


# ---- A14 benchmark and A15 required creative ----------------------------------------------------
@dataclass(frozen=True)
class BenchmarkCheck:
    delivery_id: str
    usable: bool
    reasons: list[str]  # every failed condition


@dataclass(frozen=True)
class CreativeMatch:
    ad_id: str | None  # None when no ad is clearly the best match
    scores: dict[str, float]


def _client_window_days(store: Store, req: Request) -> set[int]:
    windows = set()
    for scope in store.scopes_by_case.get(req.case_id, ()):
        for d in store.deliveries_by_scope.get(scope.scope_id, ()):
            windows |= {s.window_days for s in store.secondary_by_delivery.get(d.delivery_id, ())
                        if s.metric == req.secondary_metric}
    return windows


def benchmark_check(store: Store, req: Request, delivery_id: str) -> BenchmarkCheck:
    """A reference delivery is usable only if it reports the client's outcome and secondary in an eligible scope."""
    ref = store.delivery[delivery_id]
    scope = store.scope[ref.scope_id]
    reasons = []
    if latest_outcome(store, delivery_id, req.success_event, req.as_of).status != "confirmed":
        events = sorted({o.event for o in store.outcomes_by_delivery.get(delivery_id, ())})
        reasons.append(f"no confirmed {req.success_event} outcome by {req.as_of} (it reports {', '.join(events) or 'nothing'})")
    secondary = [s for s in store.secondary_by_delivery.get(delivery_id, ()) if s.metric == req.secondary_metric]
    if not secondary:
        reasons.append(f"no {req.secondary_metric} report")
    elif latest_secondary(store, delivery_id, req.secondary_metric, req.as_of).status != "confirmed" \
            or secondary[0].window_days not in _client_window_days(store, req):
        reasons.append(f"{req.secondary_metric} is not confirmed over the client's measurement window")
    if scope.case_id != req.case_id or scope.eligible != 1:
        reasons.append(f"{ref.scope_id} is not an eligible scope for {req.case_id}")
    return BenchmarkCheck(delivery_id, not reasons, reasons)


def _ad_tokens(ad: Ad) -> set[str]:
    slug = re.sub(r"\.[a-z0-9]+$", "", ad.media_path.rsplit("/", 1)[-1])
    return tokens(f"{ad.ad_copy or ''} {ad.cta or ''} {slug.replace('-', ' ')}") - _STOPWORDS


def creative_match(requirement: str, ads: list[Ad]) -> CreativeMatch:
    """Keyword overlap between the requirement and each ad's copy, CTA and media name. The top ad must win clearly."""
    wanted = tokens(requirement.replace("-", " ")) - _STOPWORDS
    scores = {ad.ad_id: len(wanted & _ad_tokens(ad)) / len(wanted) for ad in ads} if wanted else {}
    ranked = sorted(scores.values(), reverse=True)
    clear = len(ranked) > 0 and ranked[0] > 0 and (len(ranked) == 1 or ranked[0] > ranked[1])
    return CreativeMatch(max(scores, key=scores.get) if clear else None, scores)


# ---- A9 A/B analysis ----------------------------------------------------------------------------
_CATALOG_FIELDS = {"ad_copy": "copy", "cta": "CTA", "media_path": "media"}
_NO_LIMIT = LimitDecision(None, "cap", None)


@dataclass(frozen=True)
class ArmResult:
    arm_id: str
    ad_id: str
    candidate: Candidate  # the arm's deliveries pooled by summing parts
    excluded: tuple[tuple[str, str], ...]  # (delivery_id, why it does not count for this arm)


@dataclass(frozen=True)
class ABFinding:
    comparison_id: str
    arms: list[ArmResult]
    varied: list[str]
    held_fixed: list[str]
    isolated: bool  # exactly one element changed, and it is identified
    winner: str | None  # arm_id of the arm with the better confirmed primary result
    credit: str | None  # the element credited: isolated, and the treatment arm wins and meets the limit


def comparisons_of_case(store: Store, case_id: str) -> list[str]:
    ids = {a.comparison_id for s in store.scopes_by_case.get(case_id, ())
           for d in store.deliveries_by_scope.get(s.scope_id, ()) for a in store.ab_by_delivery.get(d.delivery_id, ())}
    return sorted(ids)


def _plain(text: str) -> str:
    return text.strip(" \u201c\u201d\"'")


def _text_changes(sentences: list[str]) -> dict[str, str]:
    """Elements the change text names outright, keyed by lower-case name."""
    found: dict[str, str] = {}

    def add(name: str, description: str) -> None:
        found.setdefault(name.lower(), description)

    for text in sentences:
        for m in re.finditer(r"\bThe ([\w ]+?) changed from (.+?) to (.+?)\.", text):
            add(m[1], f"{m[1]} ({_plain(m[2])} versus {_plain(m[3])})")
        for m in re.finditer(r"Primary ad copy language from (\w+) to (\w+)\.", text):
            add("copy language", f"copy language ({m[1]} versus {m[2]})")
        for m in re.finditer(r"changed in both ([\w ]+?) and ([\w ]+?)\.", text):
            add(m[1], m[1]), add(m[2], m[2])
        if re.search(r"Added an opening line|caption adds .+? before the original first sentence", text):
            add("opening line", "opening line")
        if re.search(r"also reports a CTA difference", text):
            add("CTA", "CTA")
        if re.search(r"different advertised PDF edition and destination", text):
            add("PDF edition", "PDF edition"), add("destination", "destination")
        if re.search(r"captions are written in different languages", text):
            add("caption language", "caption language")
    return found


def changed_elements(texts: list[str], arm_ads: list[Ad], windows: tuple[str | None, ...] = ()) -> tuple[list[str], bool]:
    """What changed between the arms, and whether every change is identified.

    "The planned comparison changed the presentation" is identified by a media or copy difference in the ad
    catalog, or else by the arms having played different windows of the same video master. Otherwise it stays an
    unidentified 'presentation' change, which blocks any credit. A text that names no change at all is an
    'unidentified change' and blocks credit the same way.
    """
    found = _text_changes(texts)
    if any("changed the presentation" in t for t in texts):
        differs = {name for f, name in _CATALOG_FIELDS.items()
                   if len({getattr(ad, f) for ad in arm_ads}) > 1}
        for name in sorted(differs & {"copy", "media"}):
            found.setdefault(name.lower(), name)
        if "CTA" in differs:
            found.setdefault("cta", "CTA")
        if not differs & {"copy", "media"}:
            if len(windows) > 1 and all(windows) and len(set(windows)) > 1:
                found.setdefault("video window", f"served video window ({' versus '.join(windows)})")
            else:
                found.setdefault("presentation", "presentation (not visible in the ad catalog)")
    if not found:
        found["unidentified"] = "an unidentified change"
    return list(found.values()), not {"presentation", "unidentified"} & found.keys()


def _held_fixed(texts: list[str], varied: list[str]) -> list[str]:
    for text in texts:
        m = re.search(r"(?:shared|settings:|^Same)\s+(.+?)\.(?:\s|$)", text)
        if m:
            items = [re.sub(r"^same ", "", x.strip(), flags=re.I) for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m[1])]
            return [i for i in items if i and not any(v.split(" (")[0].lower() in i.lower() for v in varied)]
    return ["audience", "placement", "delivery dates"]


def _arm(store: Store, req: Request, spec: QuestionSpec, arm_id: str, rows, control_scope: str) -> ArmResult:
    """T3B: only deliveries in the control's scope belong to the arm. A refill block that ran elsewhere does not."""
    deliveries = [store.delivery[r.delivery_id] for r in rows]
    in_scope = [d for d in deliveries if d.scope_id == control_scope] or deliveries
    ad_id = in_scope[0].ad_id
    used = [d for d in in_scope if d.ad_id == ad_id]
    excluded = tuple((d.delivery_id, f"ran in {d.scope_id}, not the control's {control_scope}, so it was not drawn "
                                     f"from the assigned roster") for d in deliveries if d not in used)
    candidate = pool_candidate(store, req, used[0].scope_id, ad_id, used, spec.secondary_snapshot == "settled")
    prepare(candidate, req, spec, _NO_LIMIT)
    return ArmResult(arm_id, ad_id, candidate, excluded)


def _window(store: Store, req: Request, candidate: Candidate) -> str | None:
    """The part of the video master the arm's deliveries played, from their segment reports."""
    segments = [g for d in candidate.delivery_ids for g in get_video_segments(store, d, req.as_of)]
    if not segments:
        return None
    return f"{clock(min(g.start_ms for g in segments))}\u2013{clock(max(g.end_ms for g in segments))}"


def _better(arms: list[ArmResult], req: Request) -> ArmResult | None:
    values = [(primary_metric(a.candidate, req), a) for a in arms]
    if len(arms) != 2 or any(status != "confirmed" or v is None for (v, status), _ in values):
        return None
    pick = min if req.objective == "cost_per_outcome" else max
    return pick(values, key=lambda x: x[0][0])[1]


def analyze_ab(store: Store, req: Request, spec: QuestionSpec, comparison_id: str) -> ABFinding | None:
    """Pool each arm by summing parts. None while the comparison is not reported yet (as_of)."""
    rows = sorted(get_ab_test(store, comparison_id), key=lambda r: (r.arm_id, r.delivery_id))
    if not rows or any(r.reported_on > req.as_of for r in rows):
        return None
    control_scope = store.delivery[rows[0].delivery_id].scope_id
    arm_rows = {a: [r for r in rows if r.arm_id == a] for a in sorted({r.arm_id for r in rows})}
    arms = [_arm(store, req, spec, arm_id, group, control_scope) for arm_id, group in arm_rows.items()]
    windows = tuple(_window(store, req, a.candidate) for a in arms)
    varied, identified = changed_elements([r.changed_element for r in rows], [store.ad[a.ad_id] for a in arms], windows)
    isolated = len(varied) == 1 and identified
    better = _better(arms, req)
    treatment = arms[-1]  # the control is the first arm
    credit = varied[0] if isolated and better is treatment and better.candidate.meets_limit else None
    return ABFinding(comparison_id, arms, varied, _held_fixed([r.held_fixed for r in rows], varied), isolated,
                     better.arm_id if better else None, credit)


# ---- A11 video segments -------------------------------------------------------------------------
@dataclass(frozen=True)
class SegmentStat:
    segment_report_id: str
    delivery_id: str
    ad_id: str
    window: str
    start_ms: int
    cta_clicks: int
    playbacks: int
    per_100: float  # CTA clicks per 100 playbacks at the segment start


def clock(ms: int) -> str:
    """3000 -> 00:03, 7800 -> 00:07.8"""
    minutes, seconds = divmod(ms / 1000, 60)
    return f"{int(minutes):02d}:{int(seconds):02d}" if ms % 1000 == 0 else f"{int(minutes):02d}:{seconds:04.1f}"


def segment_stats(store: Store, req: Request, delivery_ids: list[str]) -> list[SegmentStat]:
    stats = []
    for delivery_id in delivery_ids:
        for g in get_video_segments(store, delivery_id, req.as_of):
            if g.cta_clicks is not None and g.playbacks_at_start > 0:
                stats.append(SegmentStat(
                    g.segment_report_id, delivery_id, store.delivery[delivery_id].ad_id,
                    f"{clock(g.start_ms)}\u2013{clock(g.end_ms)}", g.start_ms, g.cta_clicks,
                    g.playbacks_at_start, 100 * g.cta_clicks / g.playbacks_at_start))
    return stats


def best_segment(stats: list[SegmentStat]) -> SegmentStat | None:
    return max(stats, key=lambda s: (s.per_100, -s.start_ms), default=None)


def opening_segment(stats: list[SegmentStat], like: SegmentStat) -> SegmentStat | None:
    return next((s for s in stats if s.delivery_id == like.delivery_id and s.start_ms == 0), None)


# ---- A10 test planning --------------------------------------------------------------------------
_ARMS = 2


@dataclass(frozen=True)
class TestPlan:
    option: str | None
    estimated_cost_usd: float
    available_for_test_usd: float
    fits_budget: bool
    fits_deadline: bool | None  # None when no deadline or not enough timing terms
    result_date: date | None
    required_per_arm: int | None
    available_per_arm: int | None
    why: str


def _merge(question: TestTerms | None, option: TestTerms) -> TestTerms:
    """Terms stated in the question override the quote's."""
    if question is None:
        return option
    return replace(option, **{f.name: getattr(question, f.name) for f in fields(TestTerms)
                              if getattr(question, f.name) is not None})


def _cost(t: TestTerms) -> float | None:
    if t.total_usd is not None:
        return t.total_usd
    return None if t.per_arm_usd is None else _ARMS * t.per_arm_usd + (t.one_time_fee_usd or 0.0)


def _result_date(t: TestTerms) -> date | None:
    if None in (t.start, t.required_per_arm, t.per_day, t.review_days):
        return None
    return t.start + timedelta(days=math.ceil(t.required_per_arm / t.per_day) + t.review_days)


def _evaluate(t: TestTerms, available: float) -> dict:
    cost, when = _cost(t), _result_date(t)
    sample_ok = t.required_per_arm is None or t.available_per_arm is None or t.required_per_arm <= t.available_per_arm
    late = when is not None and t.result_by is not None and when > t.result_by
    deadline = None if t.result_by is None or when is None else (sample_ok and not late)
    return {"terms": t, "cost": cost, "fits_budget": cost <= available, "sample_ok": sample_ok,
            "result_date": when, "fits_deadline": deadline, "late": late}


def _note(e: dict, available: float) -> str:
    t = e["terms"]
    parts = [f"{t.name or 'the test'} costs {usd(e['cost'])}"]
    if e["result_date"]:
        parts.append(f"reports on {e['result_date']}" + (f", after the {t.result_by} deadline" if e["late"] else ""))
    if not e["sample_ok"]:
        parts.append(f"needs {t.required_per_arm} per arm but only {t.available_per_arm} are available")
    if not e["fits_budget"]:
        parts.append(f"{usd(e['cost'] - available)} more than the {usd(available)} left after rollout")
    return ", ".join(parts)


def plan_test(question: TestTerms | None, quotes: tuple[TestTerms, ...], unallocated: float) -> TestPlan | None:
    """Price the test from the question and the quoted terms. With several options, pick the largest feasible one."""
    priced = [m for m in (_merge(question, q) for q in (quotes or (TestTerms(),))) if _cost(m) is not None]
    evaluated = [_evaluate(m, unallocated) for m in priced]
    if not evaluated:
        return None
    feasible = [e for e in evaluated if e["fits_budget"] and e["sample_ok"] and e["fits_deadline"] is not False]
    chosen = max(feasible, key=lambda e: (e["terms"].required_per_arm or 0, -e["cost"])) if feasible \
        else min(evaluated, key=lambda e: e["cost"])
    why = _note(chosen, unallocated)
    if len(evaluated) > 1:
        others = "; ".join(_note(e, unallocated) for e in evaluated if e is not chosen)
        why = (f"Chosen: {why}. Not chosen: {others}." if feasible else f"No option fits. Closest: {why}. Others: {others}.")
    t = chosen["terms"]
    return TestPlan(t.name, chosen["cost"], unallocated, chosen["fits_budget"], chosen["fits_deadline"],
                    chosen["result_date"], t.required_per_arm, t.available_per_arm, why)


# ---- proposed test ------------------------------------------------------------------------------
_ELEMENT_WORDS = (
    (r"opening line|first line|opening sentence", "opening line"), (r"\bCTA\b|button", "CTA"),
    (r"headline", "headline"), (r"caption", "caption"), (r"image|photo|render|still", "image"),
    (r"video|cut\b|clip", "video"),
)
_VIDEO_QUESTION = r"opening|timestamp|shot|frame|video|\bcut\b"


@dataclass(frozen=True)
class Proposal:
    ad_id: str | None
    element: str
    reason: str  # why a test is proposed
    segment: SegmentStat | None  # the video moment to test, when the test is about the opening
    opening: SegmentStat | None  # the current opening of the same video, for comparison
    reference: str | None  # the current copy line, when the element is text
    plan: TestPlan | None
    terms_limit_id: str | None  # the limit row whose test terms priced the plan


def _element(question: str, finding: ABFinding | None) -> str:
    if finding is not None and not finding.isolated:
        words = {w for w in re.findall(r"[a-z]{4,}", question.lower())}
        return next((v for v in finding.varied if words & set(re.findall(r"[a-z]{4,}", v.lower()))), finding.varied[0])
    return next((name for pattern, name in _ELEMENT_WORDS if re.search(pattern, question, re.I)), "primary copy")


def _target_ad(result: AllocationResult, finding: ABFinding | None, candidates: list[Candidate]) -> str | None:
    if result.steps:  # the funded ad with the most money: a test result there affects the most spend
        return max(result.steps, key=lambda s: s.amount).ad_id
    if finding is not None:
        return finding.arms[-1].ad_id
    return candidates[0].ad_id if candidates else None


def _quote(limits: dict[tuple[str, str], LimitDecision]) -> tuple[str, LimitDecision] | None:
    """The (ad, limit row) that carries test terms: the test slot belongs to that ad. First one in the case."""
    quoted = sorted((key, d) for key, d in limits.items() if d.tests)
    return (quoted[0][0][1], quoted[0][1]) if quoted else None


def propose_test(store: Store, req: Request, spec: QuestionSpec, candidates: list[Candidate],
                 result: AllocationResult, findings: list[ABFinding], stats: list[SegmentStat],
                 limits: dict[tuple[str, str], LimitDecision]) -> Proposal | None:
    """A proposed test when the question asks for one, or when the A/B changed more than one element."""
    muddled = next((f for f in findings if not f.isolated), None)
    if spec.followup_if_zero_ad:
        mine = [c for c in candidates if c.ad_id == spec.followup_if_zero_ad]
        if not mine or not all(c.primary_status == "confirmed" and c.outcomes == 0 for c in mine):
            return None
        reason = f"{spec.followup_if_zero_ad} has a settled count of zero"
    elif spec.asks_test:
        reason = "the request asks for a test"
    elif muddled is not None:
        reason = "the completed comparison changed more than one element"
    else:
        return None
    target = _target_ad(result, muddled or next(iter(findings), None), candidates)
    # the moment to test comes from the ad being rolled out when it has video data, else from any video in the case
    video = re.search(_VIDEO_QUESTION, req.question, re.I) and muddled is None
    best = (best_segment([s for s in stats if s.ad_id == target]) or best_segment(stats)) if video else None
    quote = _quote(limits)
    ad_id = spec.followup_if_zero_ad or (best.ad_id if best else None) or (quote[0] if quote else None) or target
    element = "opening shot" if best else _element(req.question, muddled)
    copy = store.ad[ad_id].ad_copy if ad_id else None
    reference = re.split(r"(?<=[.?!])\s+", copy.strip())[0] if copy and not best else None
    quoted = quote[1] if quote else None
    return Proposal(ad_id, element, reason, best, opening_segment(stats, best) if best else None, reference,
                    plan_test(spec.test, quoted.tests if quoted else (), result.unallocated),
                    quoted.limit_id if quoted else None)
