"""Template rationale: a fixed-format text built only from the computed facts."""
from __future__ import annotations

import json
import re

from pydantic import BaseModel

from agent.allocator import AllocationResult
from agent.comparisons import ABFinding, ArmResult, Proposal, SegmentStat
from agent.factpack import yes_no_question
from agent.llm import LLM, LLMError, QuotaExhausted
from agent.metrics import primary_metric, usd
from agent.models import Candidate, Request
from agent.spec import QuestionSpec

_RANKED_BY = {
    "cost_per_outcome": "lowest cost per outcome",
    "net_value": "highest net value per dollar",
    "max_confirmed_outcomes": "most confirmed outcomes per dollar",
}
_BINDING = {"ad_limit": "its ad spend limit", "scope_cap": "the scope spend cap", "shared_cap": "the shared cap",
            "budget": "the remaining budget", "block": "its signed block price",
            "option": "its fixed booking option"}
_SHOWN_EXCLUSIONS = 3


_COMMIT = re.compile(r"\bcan we (?:commit|spend|use|fund)\b", re.I)
_HOW_MANY = re.compile(r"\bhow many dollars\b", re.I)
_AFFECT = re.compile(r"comparison[^.?]{0,40}\baffect\b[^.?]{0,20}\bspend", re.I)
_AWAITING = re.compile(r"awaiting approval|not (?:yet )?approved|pending approval", re.I)


def _names(candidates: list[Candidate]) -> str:
    return ", ".join(dict.fromkeys(c.ad_id for c in candidates))


def _direct_answer(req: Request, spec: QuestionSpec | None, result: AllocationResult, findings: list[ABFinding],
                   comparisons: list[dict]) -> str | None:
    """The first sentence: the yes/no or 'how many dollars' answer, or the effect of the comparison on today's spend."""
    total = req.budget_usd - result.unallocated
    if _COMMIT.search(req.question):
        if not total:
            return "No, nothing can be committed:"
        return f"Yes, {usd(total)} can be committed:" if not result.unallocated else \
            f"No, only {usd(total)} of the {usd(req.budget_usd)} can be committed:"
    if _HOW_MANY.search(req.question):
        return f"All {usd(total)} can go in:" if not result.unallocated else f"{usd(total)} of the {usd(req.budget_usd)} can go in:"
    if findings and (spec and spec.family == "CREDIT_EDIT" or re.search(r"\bwhat (?:can|could) (?:we|the team) (?:claim|credit)", req.question, re.I)):
        credited = [f for f in findings if f.credit]
        return (f"Yes, the improvement can be credited to {credited[0].varied[0]}:" if credited
                else "No, no single creative element can be credited:")
    if _AFFECT.search(req.question):
        reasons = []
        if any(c["status"] == "proposed" for c in comparisons):
            reasons.append("the proposed test is only a proposal" + (" and is awaiting approval" if _AWAITING.search(req.question) else ""))
        if any(not f.credit for f in findings):
            reasons.append("the completed comparison does not isolate one change")
        if reasons:
            return f"No, the comparison should not change today's spend: {' and '.join(reasons)}, so {usd(total)} follows the confirmed results."
    return None


def _rules(spec: QuestionSpec | None, candidates: list[Candidate]) -> list[str]:
    """Sentences for the rules of the request that applied."""
    if spec is None:
        return []
    out = []
    if spec.min_confirmed_outcomes:
        met = [c for c in candidates if not c.excluded_reason and c.outcomes and c.outcomes >= spec.min_confirmed_outcomes]
        missed = [c for c in candidates if (c.excluded_reason or "").startswith("unproven")]
        who = [f"met by {_names(met)}" if met else "", f"missed by {_names(missed)}" if missed else ""]
        if met or missed:
            out.append(f"The rule of at least {spec.min_confirmed_outcomes} confirmed outcomes was {' and '.join(w for w in who if w)}.")
    if spec.shared_cap:
        out.append(f"A shared cap of {usd(spec.shared_cap.amount_usd)} covers {', '.join(spec.shared_cap.ad_ids)} together.")
    if spec.allocation_mode == "single_block":
        out.append("This is one signed block, so it goes whole to a single placement.")
    if spec.required_creative:
        out.append(f"Only placements with the required creative ({spec.required_creative}) qualify.")
    return out


def _fact_sentences(facts: dict | None) -> list[str]:
    """Sentences for the extra facts a question asked for: the deck's claimed winner, the required creative."""
    facts = facts or {}
    out = []
    if facts.get("claim"):
        event = facts["claim"][0]["claim_event"].replace("_", " ")
        leads = [f"{x['ad_id']} leads {x['scope_id']} and " + ("is funded" if x["funded"] else f"is not funded ({x['reason']})")
                 for x in facts["claim"]]
        out.append(f"By the deck's claimed metric ({event}), {'; '.join(leads)}.")
    if facts.get("creative_match") and facts["creative_match"].get("ad_id"):
        out.append(f"The required creative matches {facts['creative_match']['ad_id']}.")
    return out


def _comparison_sentence(findings: list[ABFinding], comparisons: list[dict]) -> str | None:
    done = " ".join(f"Comparison {f.comparison_id}: " + (f"the improvement can be credited to {f.varied[0]}." if f.credit
                                                           else "no single element can be credited.") for f in findings[:2])
    proposed = next((c for c in comparisons if c["status"] == "proposed"), None)
    if proposed:
        arms = proposed.get("arms") or []
        text = (f"Recommended comparison: {arms[0]} versus {arms[1]}, varying {', '.join(proposed.get('varied') or [])}"
                if len(arms) == 2 else "Recommended comparison: a one-element test")
        if proposed.get("feasibility"):
            text += f"; {proposed['feasibility']}" + ("" if proposed.get("fits_budget") else ", which does not fit the budget")
        return f"{done} {text}.".strip()
    return done or None


def template_rationale(req: Request, result: AllocationResult, candidates: list[Candidate],
                       spec: QuestionSpec | None = None, findings: list[ABFinding] = (),
                       comparisons: list[dict] = (), facts: dict | None = None) -> str:
    """Deterministic text built only from the computed facts: the answer first, then the rules, the allocation, why
    the others were not funded, why money stays unallocated, and the comparison."""
    limit = f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}%"
    total = req.budget_usd - result.unallocated
    direct = _direct_answer(req, spec, result, list(findings), list(comparisons))
    if result.steps:
        lines = "; ".join(f"{s.ad_id} in {s.scope_id} gets {usd(s.amount)} ({_BINDING[s.binding]})" for s in result.steps[:3])
        more = len(result.steps) - 3
        body = (f"funded {len(result.steps)} placement(s) for {usd(total)} of the {usd(req.budget_usd)} budget, ranked by "
                f"{_RANKED_BY[req.objective]} among placements meeting {limit}: {lines}{f'; and {more} more' if more > 0 else ''}.")
    else:
        body = (f"no placement could be funded: none had a confirmed result meeting {limit} within its spend caps "
                f"at the {req.as_of} cutoff.")
    if direct and direct.endswith(":"):  # an answer that leads into the allocation
        sentences = [f"{direct} {body}"]
    else:
        sentences = ([direct] if direct else []) + [body[0].upper() + body[1:]]
    sentences += _rules(spec, candidates) + _fact_sentences(facts)
    excluded = [c for c in candidates if c.excluded_reason]
    if excluded:
        shown = "; ".join(f"{c.ad_id} in {c.scope_id} ({c.excluded_reason})" for c in excluded[:_SHOWN_EXCLUSIONS])
        more = len(excluded) - _SHOWN_EXCLUSIONS
        sentences.append(f"Not funded: {shown}{f'; and {more} more' if more > 0 else ''}.")
    if result.unallocated:
        why = ("the funded placements reached their limits and no other placement qualified" if result.steps
               else "no placement qualified")
        sentences.append(f"{usd(result.unallocated)} stays unallocated because {why}.")
    else:
        sentences.append("Nothing stays unallocated.")
    comparison = _comparison_sentence(list(findings), list(comparisons))
    if comparison:
        sentences.append(comparison)
    return " ".join(sentences)


_GOAL = {
    "cost_per_outcome": "cost per qualifying outcome falls",
    "net_value": "net value per dollar rises",
    "max_confirmed_outcomes": "confirmed qualifying outcomes rise",
}


def _words(name: str) -> str:
    return name.replace("_", " ")


def _arm_sentence(arm: ArmResult, req: Request) -> str:
    c = arm.candidate
    value, status = primary_metric(c, req)
    if status != "confirmed":
        primary = f"qualifying outcomes {status}"
    elif req.objective == "cost_per_outcome":
        primary = f"{c.outcomes} qualifying outcomes at {usd(value)} each"
    elif req.objective == "net_value":
        primary = f"{c.outcomes} qualifying outcomes, net {usd(value)}"
    else:
        primary = f"{c.outcomes} qualifying outcomes"
    if c.sec_status != "confirmed":
        secondary = f"{_words(req.secondary_metric)} {c.sec_status}"
    else:
        verdict = "meets" if c.meets_limit else "misses"
        secondary = (f"{_words(req.secondary_metric)} {c.sec_rate_pct:.2f}% ({c.sec_num} of {c.sec_den}), "
                     f"{verdict} {req.secondary_operator} {req.secondary_limit_pct:g}%")
    return f"{arm.arm_id} ({arm.ad_id}, {', '.join(c.delivery_ids)}): {usd(c.spend)} spent, {primary}, {secondary}."


def finding_text(f: ABFinding, req: Request) -> str:
    """What a completed comparison showed: per-arm results, exclusions, and what can be credited."""
    parts = [_arm_sentence(a, req) for a in f.arms]
    parts += [f"Excluded {d} from {a.arm_id}: it {why}." for a in f.arms for d, why in a.excluded]
    if f.credit:
        parts.append(f"Only {f.varied[0]} changed, the treatment arm did better and it meets the limit, so the "
                     f"improvement can be credited to it.")
    elif f.isolated and f.winner == f.arms[0].arm_id:
        parts.append(f"Only {f.varied[0]} changed, and the control arm did better, so the change is not credited "
                     f"with an improvement.")
    elif f.isolated:
        parts.append(f"Only {f.varied[0]} changed, but a result is pending or the treatment arm misses the limit, "
                     f"so nothing is credited yet.")
    else:
        parts.append(f"The comparison changed {len(f.varied)} element(s): {'; '.join(f.varied)}. "
                     f"No single element can be credited, so an isolating test is needed.")
    return " ".join(parts)


def decision_rule(req: Request) -> str:
    return (f"Switch if {_GOAL[req.objective]} and {_words(req.secondary_metric)} stays "
            f"{req.secondary_operator} {req.secondary_limit_pct:g}% after both arms settle.")


def proposal_arms(p: Proposal) -> list[str]:
    if p.segment:
        return ["Current opening", f"Opening on the {p.segment.window} shot"]
    ad = p.ad_id or "the ad"
    return [f"Current {ad} {p.element}", f"{ad} with a revised {p.element}"]


def segment_reason(seg: SegmentStat, opening: SegmentStat | None) -> str:
    text = f"It drew {seg.cta_clicks} CTA clicks from {seg.playbacks} playbacks ({seg.per_100:.2f} per 100)"
    return text + (f", versus {opening.per_100:.2f} per 100 in the opening." if opening else ".")


# ---- LLM narrative (T51) ------------------------------------------------------------------------
class ComparisonText(BaseModel):
    index: int  # position in the fact pack's "comparisons"
    finding: str | None = None  # analyzed entries
    arms: list[str] | None = None  # proposed entries: two short arm names
    varied: list[str] | None = None
    held_fixed: list[str] | None = None
    decision_rule: str | None = None


class CreativeText(BaseModel):
    index: int  # position in the fact pack's "creative"
    proposed_change: str
    reason: str


class Narrative(BaseModel):
    rationale: str
    comparisons: list[ComparisonText] = []
    creative: list[CreativeText] = []


SYSTEM = """You write the text of a marketing budget plan from a JSON fact pack. Python already decided the allocation and \
computed every number. You only explain it.

Rules
- Use only numbers and ids in the pack. Never add, subtract, multiply or round differently: a total is allowed only if the \
pack states it (money "$3.94", rates "5.88%"). Never change an allocation, metric, status or funded ad.
- Pending means pending (say when it settles if the pack does). Credit a creative element only if the comparison's "credit" \
is not null. Otherwise say it does not isolate the change.
- Answer every question and instruction in case.question, in order. A yes/no question starts with "Yes" or "No". Name each \
funded ad (candidates with funded_usd) with its scope and dollars, and the unallocated amount. Say "fund" only for those. If \
none is funded, say so and why. If case.answer_starts_with is present, the rationale starts with that word.
- Cite the exact timestamp, image detail or copy line when the pack has one (reference, media, clearance). Without "media", \
use reference, copy and segment data only.
- If asked how a test or edit is judged, put it in decision_rule with the pack's metric and limit. If asked to compare two \
measurements, give both numbers.
- Plain, short sentences.

Output (JSON)
- rationale: 2 to 4 sentences: what to fund and why, the secondary-limit check, what is held back, what would change the plan.
- comparisons: exactly one item per pack comparison, by index (the first is 0). If the pack list is empty, return an empty list. analyzed: finding (what changed, each arm's primary and \
secondary, who met the limit, what is pending, what can be credited). proposed: arms (two short names), varied (one element), \
held_fixed, decision_rule; say whether a priced test fits.
- creative: exactly one item per pack creative entry, by index (empty pack list: empty list): proposed_change (a short brief: scene or copy, and call to \
action) and reason (the evidence).
"""

_ID = re.compile(r"\b(?:ad|scope|delivery|case|campaign)_\d+\b|\b(?:ab-test|ad-limit|video-segment|outcome-report|secondary-report)_\d+\b")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
_MAX_SENTENCES = 5
_NARRATIVE_TOKENS = 1000  # the reply is about 300 tokens and never above 800. Groq counts max_tokens against the minute budget


def _texts(n: Narrative) -> list[str]:
    texts = [n.rationale]
    for c in n.comparisons:
        texts += [c.finding or "", c.decision_rule or "", *(c.arms or []), *(c.varied or []), *(c.held_fixed or [])]
    for c in n.creative:
        texts += [c.proposed_change, c.reason]
    return texts


def _values(text: str) -> list[float]:
    return [float(m.strip("$%").replace(",", "")) for m in _NUM.findall(_ID.sub(" ", _DATE.sub(" ", text)))]


def _checked_claims(text: str) -> list[str]:
    """Money values, percentages and decimals. Small counts and dates are not checked."""
    cleaned = _ID.sub(" ", _DATE.sub(" ", text))
    return [m for m in _NUM.findall(cleaned) if m.startswith("$") or m.endswith("%") or "." in m]


def _in_pack(claim: str, allowed: list[float]) -> bool:
    value = float(claim.strip("$%").replace(",", "").rstrip("."))
    places = len(claim.rstrip("%").split(".")[1]) if "." in claim else 0
    return any(round(a, places) == round(value, places) for a in allowed)


_NEGATION = re.compile(r"\b(?:not|no|nothing|cannot|never|without)\b|n't", re.I)


def credits_an_element(text: str) -> bool:
    """True if a sentence mentions credit without a negation in it ("no single element can be credited")."""
    return any(re.search("credit", s, re.I) and not _NEGATION.search(s) for s in re.split(r"(?<=[.!?;])\s+", text))


def validate_narrative(n: Narrative, pack: dict, comparisons: list[dict], creative: list[dict]) -> list[str]:
    """Every problem found. Empty means the text may be used."""
    problems = []
    pack_text = json.dumps(pack, ensure_ascii=False)
    allowed_ids, allowed = set(_ID.findall(pack_text)), _values(pack_text)
    if not n.rationale.strip() or len(re.findall(r"[.!?](?:\s|$)", n.rationale)) > _MAX_SENTENCES:
        problems.append(f"rationale must be 1 to {_MAX_SENTENCES} sentences")
    if yes_no_question(pack["case"]["question"]) and not re.match(r"\s*(?:yes|no)\b", n.rationale, re.I):
        problems.append("the request opens with a yes/no question, so the rationale must start with Yes or No")
    for c in n.comparisons:
        if not 0 <= c.index < len(comparisons):
            problems.append(f"comparison index {c.index} does not exist")
        elif comparisons[c.index]["status"] == "analyzed" and not (c.finding or "").strip():
            problems.append(f"comparison {c.index} needs a finding")
        elif comparisons[c.index]["status"] == "proposed" and not ((c.decision_rule or "").strip() and c.arms and len(c.arms) == 2):
            problems.append(f"comparison {c.index} needs two arms and a decision_rule")
    problems += [f"creative index {c.index} does not exist" for c in n.creative if not 0 <= c.index < len(creative)]
    problems += [f"comparison {i} has no text" for i in range(len(comparisons)) if i not in {c.index for c in n.comparisons}]
    problems += [f"creative {i} has no text" for i in range(len(creative)) if i not in {c.index for c in n.creative}]
    analyzed = [c for c in pack["comparisons"] if c.get("status") == "analyzed"]
    if analyzed and not any(c.get("credit") for c in analyzed):
        problems += ["no comparison in the pack credits an element, so no text may credit one"
                     for text in _texts(n) if credits_an_element(text)][:1]
    for text in _texts(n):
        problems += [f"id {i} is not in the fact pack" for i in sorted(set(_ID.findall(text)) - allowed_ids)]
        problems += [f"number {m} is not in the fact pack" for m in _checked_claims(text) if not _in_pack(m, allowed)]
    return sorted(set(problems))


def apply_narrative(n: Narrative, comparisons: list[dict], creative: list[dict]) -> tuple[list[dict], list[dict]]:
    """Replace only the text fields. Ids, statuses, costs and arm ids of analyzed entries stay as computed."""
    comparisons, creative = [dict(c) for c in comparisons], [dict(c) for c in creative]
    for c in n.comparisons:
        target = comparisons[c.index]
        if target["status"] == "analyzed":
            target["finding"] = c.finding or target["finding"]
        else:
            target.update({k: v for k, v in (("arms", c.arms), ("varied", c.varied), ("held_fixed", c.held_fixed),
                                              ("decision_rule", c.decision_rule)) if v})
    for c in n.creative:
        creative[c.index].update(proposed_change=c.proposed_change, reason=c.reason)
    return comparisons, creative


def write_with_llm(llm: LLM, pack: dict, comparisons: list[dict], creative: list[dict],
                   role: str = "text") -> tuple[Narrative | None, list[str]]:
    """One call. A rejected text gets one retry that lists the problems, then None (the template is used)."""
    ask, problems = json.dumps(pack, ensure_ascii=False, separators=(",", ":")), []
    for attempt in range(2):
        user = ask if not problems else f"{ask}\n\nYour previous text was rejected. Fix these and use only the pack: {problems}"
        try:
            reply = llm.structured(purpose="narrative", system=SYSTEM, user=user, schema=Narrative,
                                   max_tokens=_NARRATIVE_TOKENS, role=role)
        except QuotaExhausted:
            raise
        except LLMError as exc:
            return None, [str(exc)]
        problems = validate_narrative(reply.value, pack, comparisons, creative)
        if not problems:
            return reply.value, []
    return None, problems
