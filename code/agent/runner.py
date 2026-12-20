"""Per-case pipeline: spec -> evidence -> candidates -> gate -> allocation mode -> validated row + trace."""
from __future__ import annotations

import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from agent import config
from agent.allocator import AllocationResult, allocate, allocate_options, allocate_single_block
from agent.assist import break_tie, fill_unknown
from agent.comparisons import (
    ABFinding, CreativeMatch, Proposal, SegmentStat, analyze_ab, benchmark_check, comparisons_of_case,
    creative_match, propose_test, segment_stats,
)
from agent import factpack
from agent.factpack import ads_to_describe, build_fact_pack, clearance_notes, peer_note
from agent.llm import LLM, PROMPT_VERSION, QuotaExhausted
from agent.media import describe
from agent.limits import LimitDecision, resolve_limit
from agent.metrics import build_candidates, claimed_winner, gate, pooled_metrics, prepare, project_block
from agent.models import Candidate, Request
from agent.narrative import SYSTEM, apply_narrative, template_rationale, validate_narrative, write_with_llm
from agent.output import (
    assemble_row, comparison_evidence, comparison_objects, creative_objects, evidence_refs, metrics_order,
    validate_row,
)
from agent.spec import QuestionSpec, parse_question
from agent.store import Store
from agent.tools import TraceRecorder, get_ad_limits


@dataclass
class Plan:
    candidates: list[Candidate]
    limits: dict[tuple[str, str], LimitDecision]
    result: AllocationResult
    findings: list[ABFinding]
    segments: list[SegmentStat]
    proposal: Proposal | None
    facts: dict  # computed answers for the narrative: creative match, benchmark, claim, pooled, headroom


def _spec_exclusion(store: Store, spec: QuestionSpec, c: Candidate, creative_ad: str | None) -> str | None:
    region = store.scope[c.scope_id].region
    if region and region.lower() in (r.lower() for r in spec.excluded_regions):
        return f"{region} is closed for this buy"
    if creative_ad is not None and c.ad_id != creative_ad:
        return f"does not use the required creative ({spec.required_creative})"
    return None


def _signed_blocks(fundable: list[Candidate], limits: dict, spec: QuestionSpec) -> list[Candidate]:
    """Single-block mode: the price is the visible block or finance limit. Others cannot be booked as a block."""
    blocks = []
    for c in fundable:
        limit = limits[(c.scope_id, c.ad_id)]
        if limit.kind in ("block", "finance") and limit.amount:
            project_block(c, limit.amount, spec.project_floor)
            blocks.append(c)
        else:
            c.excluded_reason = "no signed block price"
    return blocks


def _option_steps(store: Store, req: Request, spec: QuestionSpec, candidates: list[Candidate],
                  limits: dict, scope_caps: dict) -> AllocationResult:
    """Booking options: each leg must resolve to a fundable (ad, market) of the case."""
    where = {}
    for c in candidates:
        if not c.excluded_reason:
            where[(c.ad_id, store.scope[c.scope_id].region)] = (c.scope_id, limits[(c.scope_id, c.ad_id)].amount)
    return allocate_options(spec.booking_options, where, scope_caps, req.budget_usd, req.secondary_operator,
                            req.secondary_limit_pct, spec.market_rate_cap_pct)


def _facts(store: Store, req: Request, spec: QuestionSpec, candidates: list[Candidate],
           creative, result: AllocationResult) -> dict:
    funded = {(s.scope_id, s.ad_id) for s in result.steps}
    facts: dict = {}
    if spec.required_creative:
        facts["creative_match"] = {"requirement": spec.required_creative, "ad_id": creative.ad_id,
                                   "scores": creative.scores}
    if spec.reference_delivery_id:
        facts["benchmark"] = asdict(benchmark_check(store, req, spec.reference_delivery_id))
    if spec.claim_metric:
        facts["claim"] = [asdict(x) for x in claimed_winner(store, req, candidates, funded, spec.claim_metric)]
    if "pooled_cpo" in spec.sub_questions:
        facts["pooled"] = [asdict(x) for x in pooled_metrics(candidates, {a for _, a in funded})]
    if "headroom" in spec.sub_questions:
        facts["headroom"] = [{"scope_id": s, "ad_id": a, "usd": usd} for (s, a), usd in result.headroom.items()]
    return facts


def _resolve_tie(llm: LLM | None, store: Store, spec: QuestionSpec, match: CreativeMatch) -> tuple[CreativeMatch, list[str]]:
    """A15 tie-break: the LLM picks between the equally scored ads only. Without an LLM the tie gates nothing."""
    top = max(match.scores.values(), default=0)
    tied = sorted(a for a, score in match.scores.items() if score == top)
    if match.ad_id is not None or llm is None or top == 0 or len(tied) < 2:
        return match, []
    ads = [store.ad[a] for a in tied]
    picked = break_tie(llm, spec.required_creative, ads, {a.ad_id: describe(llm, store, a) for a in ads})
    return replace(match, ad_id=picked), tied


def plan_case(store: Store, req: Request, spec: QuestionSpec, llm: LLM | None = None) -> Plan:
    candidates = build_candidates(store, req, spec.secondary_snapshot == "settled")
    limits = {(c.scope_id, c.ad_id): resolve_limit(get_ad_limits(store, c.scope_id, c.ad_id, req.as_of))
              for c in candidates}
    scope_caps = {c.scope_id: store.scope[c.scope_id].max_spend_usd for c in candidates}
    ad_caps = {key: decision.amount for key, decision in limits.items()}
    creative, tied = (_resolve_tie(llm, store, spec, creative_match(
        spec.required_creative, [store.ad[a] for a in sorted({c.ad_id for c in candidates})])) if spec.required_creative
        else (None, []))
    for c in candidates:
        prepare(c, req, spec, limits[(c.scope_id, c.ad_id)])
        c.excluded_reason = _spec_exclusion(store, spec, c, creative and creative.ad_id) or gate(
            c, req, scope_caps[c.scope_id], ad_caps[(c.scope_id, c.ad_id)], spec.min_confirmed_outcomes)
    fundable = [c for c in candidates if not c.excluded_reason]
    if spec.allocation_mode == "single_block":
        blocks = _signed_blocks(fundable, limits, spec)
        result = allocate_single_block(blocks, scope_caps, req.budget_usd, req.objective == "net_value")
    elif spec.allocation_mode == "options":
        result = _option_steps(store, req, spec, candidates, limits, scope_caps)
    else:
        result = allocate(fundable, scope_caps, ad_caps, req.budget_usd, spec.shared_cap)
    findings = [f for f in (analyze_ab(store, req, spec, c) for c in comparisons_of_case(store, req.case_id)) if f]
    segments = segment_stats(store, req, [d for c in candidates for d in c.delivery_ids])
    proposal = propose_test(store, req, spec, candidates, result, findings, segments, limits)
    facts = _facts(store, req, spec, candidates, creative, result)
    if tied:
        facts["creative_match"]["tied"] = tied
    return Plan(candidates, limits, result, findings, segments, proposal, facts)


def _limit_text(store: Store, req: Request) -> str:
    scopes = {s.scope_id for s in store.scopes_by_case.get(req.case_id, ())}
    return " ".join(x.reason for (scope_id, _), rows in store.limits_by_scope_ad.items() if scope_id in scopes
                    for x in rows if x.reported_on <= req.as_of)


def _checkpoint(case_id: str) -> Path:
    return config.CACHE_DIR / "rows" / f"{case_id}.json"


def _row_key(template_row: dict) -> str:
    """A finished case is reused only when everything its text depends on is unchanged: the computed row, the
    prompt, the fact-pack builder, the model routing and the validator."""
    code = "".join(inspect.getsource(part) for part in (factpack, validate_narrative, _llm_text))
    text = json.dumps(template_row, sort_keys=True) + PROMPT_VERSION + SYSTEM + code + json.dumps(config.FAMILY_ROLE, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _llm_text(store, req, spec, plan, ordered, comparisons, creative, clearance, evidence, llm):
    """The text from the LLM (or None), the reasons it was rejected, and the ads whose media could not be described.

    A missing description (no vision provider, 402/403, cap reached) is not an error: the creative text is then
    written from the segment and copy references already in the fact pack.
    """
    ads = ads_to_describe(store, req, spec, plan, clearance)
    media = {ad.ad_id: d for ad in ads if (d := describe(llm, store, ad))}
    pack = build_fact_pack(store, req, spec, plan, ordered, comparisons, creative, clearance, media)
    role = config.FAMILY_ROLE.get(spec.family, "text")
    plain = spec.allocation_mode == "greedy" and spec.shared_cap is None and not spec.asks_test
    if comparisons or creative or not plain:  # anything beyond a plain allocation goes to the stronger model
        role = "text"
    narrative, problems = write_with_llm(llm, pack, comparisons, creative, role)
    return narrative, problems, [ad.ad_id for ad in ads if ad.ad_id not in media]


def run_case(store: Store, case_id: str, trace_dir: Path = config.TRACES_DIR, llm: LLM | None = None,
             template_families: frozenset = frozenset(), finalize: bool = False) -> dict[str, str]:
    """The finished row. Raises QuotaExhausted when the LLM's daily quota stops the case: it is left pending.

    With finalize, a case that has no checkpoint is not sent to the LLM: it gets the template text.
    """
    req = store.requests[case_id]
    spec = parse_question(req)
    chosen = spec.family in template_families  # this family was chosen to use the template text
    if chosen:
        llm = None
    with TraceRecorder(case_id, trace_dir) as trace:
        if llm and spec.unknown_fields:
            spec = fill_unknown(llm, spec, req, _limit_text(store, req))
        plan = plan_case(store, req, spec, llm)
        ordered = metrics_order(plan.candidates, plan.result.steps)
        clearance = clearance_notes(plan)
        peer = peer_note(store, req, spec)
        extra = comparison_evidence(plan.findings, plan.proposal) + ([(peer['ad_id'], f"Peer creative from {peer['brand']}.")] if peer else [])
        evidence = evidence_refs(req, store.scope, ordered, plan.limits, extra)
        comparisons = comparison_objects(plan.findings, plan.proposal, req)
        creative = creative_objects(plan.proposal, plan.findings, clearance, peer)
        rationale = template_rationale(req, plan.result, ordered, spec, plan.findings, comparisons, plan.facts)
        row = assemble_row(req, plan.result, ordered, evidence, rationale, creative, comparisons)
        narrative_source, rejected, media_skipped = "template", [], []
        if chosen:
            narrative_source = "template: chosen family"
        elif finalize and not llm:
            narrative_source = "template: quota/deadline"
        if llm:
            key, saved = _row_key(row), _checkpoint(case_id)
            if saved.exists() and json.loads(saved.read_text(encoding="utf-8"))["key"] == key:
                row, narrative_source = json.loads(saved.read_text(encoding="utf-8"))["row"], "checkpoint"
            elif finalize:
                narrative_source = "template: quota/deadline"
            else:
                try:
                    narrative, rejected, media_skipped = _llm_text(
                        store, req, spec, plan, ordered, comparisons, creative, clearance, evidence, llm)
                except QuotaExhausted as exc:
                    trace.add("narrative", {"source": "pending", "rejected": [str(exc)], "media_skipped": []})
                    raise
                if narrative:
                    comparisons, creative = apply_narrative(narrative, comparisons, creative)
                    row = assemble_row(req, plan.result, ordered, evidence, narrative.rationale, creative, comparisons)
                    narrative_source = "llm"
        problems = validate_row(row, req.budget_usd)
        if llm and narrative_source == "llm" and not problems:
            _checkpoint(case_id).parent.mkdir(parents=True, exist_ok=True)
            _checkpoint(case_id).write_text(json.dumps({"key": key, "row": row}, ensure_ascii=False) + "\n",
                                            encoding="utf-8", newline="\n")
        trace.add("spec", spec.model_dump(mode="json"))
        trace.add("candidates", [asdict(c) for c in ordered])
        trace.add("caps", [{"scope_id": s, "ad_id": a, **asdict(d)} for (s, a), d in plan.limits.items()])
        trace.add("allocation_steps", [asdict(s) for s in plan.result.steps])
        trace.add("facts", plan.facts | {"ab_tests": [asdict(f) for f in plan.findings],
                                         "segments": [asdict(s) for s in plan.segments],
                                         "proposal": asdict(plan.proposal) if plan.proposal else None,
                                         "clearance": clearance})
        trace.add("narrative", {"source": narrative_source, "rejected": rejected, "media_skipped": media_skipped})
        trace.add("output_row", row)
        trace.add("validation_problems", problems)
    if problems:
        raise ValueError(f"{case_id}: invalid row: {'; '.join(problems)}")
    return row


def _run_or_pending(store, case_id, trace_dir, llm, template_families, finalize):
    try:
        return run_case(store, case_id, trace_dir, llm, template_families, finalize)
    except QuotaExhausted:
        if finalize:  # a call the planning step still needed hit the quota: this case gets the template
            return run_case(store, case_id, trace_dir, None, template_families, finalize)
        return None


def run_cases(store: Store, case_ids: list[str], llm: LLM | None = None, workers: int = config.LLM_WORKERS,
              trace_dir: Path = config.TRACES_DIR, template_families: frozenset = frozenset(),
              finalize: bool = False) -> list[dict | None]:
    """Rows in the order of case_ids, None for a case left pending by a daily quota. With an LLM the cases run on
    a thread pool of `workers`. A rerun skips the finished cases (checkpoints) and picks the pending ones up.
    With finalize no case is left pending: those without a checkpoint get the template text."""
    if llm is None or workers <= 1:
        return [_run_or_pending(store, c, trace_dir, llm, template_families, finalize) for c in case_ids]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda c: _run_or_pending(store, c, trace_dir, llm, template_families, finalize), case_ids))
