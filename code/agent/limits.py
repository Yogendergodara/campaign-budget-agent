"""A5: pick the binding ad limit, read its kind, and parse the terms that sit in its text."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from datetime import date

from agent.models import AdLimit, TestTerms
from agent.spec import month_day

Kind = Literal["cap", "block", "finance", "test_terms", "creative_rule"]

# First match wins, so the specific kinds come before the broad keyword lists.
_KINDS: tuple[tuple[Kind, str], ...] = (
    ("block", r"indivisible|no partial placement"),
    ("finance", r"finance (?:terms|revision)|contribution (?:is )?\$"),
    ("test_terms", r"\bper arm\b|each arm|\bsetup is\b|available per arm"),
    ("cap", r"cleared up to \$|supports only \$|can support \$|no remaining eligible"),
    ("creative_rule", r"\b(?:requires?|needs?|must|show(?:s|n)?|keep|artwork|caption|render|image|photo|footage|clip"
                      r"|cut|card|gallery|tile|overlay|thumbnail|wording|names the other market|accepts exactly one"
                      r"|art request|mock-up|layout|draft|quote was|assumed|initial (?:request|order)|brief|replaces"
                      r"|restores|resumes|adds|handed|withdrawn|talent|slot spec|booking proposal|trafficking handoff"
                      r"|cross-check|creative|unit|placement takes|motion|version|expected|only the)\b"),
    ("cap", r"approval|clearance|ceiling|capacity|allocation|release|provisional|quote|window"),
)
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten".split())}


@dataclass(frozen=True)
class LimitDecision:
    amount: float | None  # None = no ad-level limit, 0 = blocked. For a block or finance row: the full price
    kind: Kind
    limit_id: str | None
    unit_value_usd: float | None = None  # finance rows: contribution per qualifying outcome, before incentive
    tests: tuple[TestTerms, ...] = ()  # test_terms rows: one entry per quoted option
    reason: str | None = None  # the row's text (a creative_rule row's text is the requirement)


def classify_reason(reason: str) -> Kind | None:
    """The kind of an ad_limits reason text. None means no keyword matched (the tests keep this at 0 rows)."""
    return next((kind for kind, pattern in _KINDS if re.search(pattern, reason, re.I)), None)


def _number(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.I)
    return float(match.group(1)) if match else None


def _count(pattern: str, text: str) -> int | None:
    value = _number(pattern, text)
    return None if value is None else int(value)


def _start(reason: str, ref: date) -> date | None:
    match = re.search(r"(?:test slot is|begins|starts?)\s+(?:(\d{4}-\d{2}-\d{2})|(" + _MONTHS + r") (\d{1,2}))",
                      reason, re.I)
    if not match:
        return None
    return date.fromisoformat(match[1]) if match[1] else month_day(match[2].capitalize(), match[3], ref)


def _review_days(reason: str) -> int | None:
    review = re.search(r"allow (\w+) (?:more )?days? after delivery", reason, re.I)
    return _NUMBER_WORDS.get(review.group(1).lower()) if review else None


def parse_test_terms(reason: str, ref: date) -> TestTerms:
    """A10 inputs from a limit text: per-arm media, one-time setup, sample sizes, daily rate, review days, start.

    `ref` (the row's reported_on) resolves dates written without a year.
    """
    fee = _number(r"setup is \$(\d+(?:\.\d+)?) once", reason)
    return TestTerms(
        per_arm_usd=_number(r"\$(\d+(?:\.\d+)?) (?:for each|per) arm", reason),
        one_time_fee_usd=0.0 if fee is None and re.search(r"no setup charge", reason, re.I) else fee,
        required_per_arm=_count(r"\b(\d+) (?:distinct|unique) (?:eligible )?\w+", reason),
        available_per_arm=_count(r"\b(\d+) available per arm", reason),
        per_day=_count(r"\b(\d+) (?:assigned )?per arm (?:per|each) day", reason),
        review_days=_review_days(reason),
        start=_start(reason, ref),
    )


def parse_test_options(reason: str, ref: date) -> tuple[TestTerms, ...]:
    """A quote can list options ('Standard costs $28 total, needs 24 ... Accelerated costs $22 total, ...')."""
    shared = parse_test_terms(reason, ref)
    quotes = re.findall(r"\b(\w+) costs \$(\d+(?:\.\d+)?) total, ([^.]*)\.", reason)
    if not quotes:
        return (shared,)
    return tuple(TestTerms(
        name=name, total_usd=float(total), required_per_arm=_count(r"needs (\d+)", detail),
        available_per_arm=_count(r"has (\d+) [\w ]*?per arm in total", detail),
        per_day=_count(r"(?:delivers?|deliver) (\d+) per arm per day", detail),
        review_days=shared.review_days, start=shared.start) for name, total, detail in quotes)


def resolve_limit(visible: list[AdLimit]) -> LimitDecision:
    """Newest visible row wins. remaining_capacity matters only when it is 0 (blocked)."""
    if not visible:
        return LimitDecision(None, "cap", None)
    newest = max(visible, key=lambda x: (x.reported_on, x.effective_on))
    kind = classify_reason(newest.reason) or "cap"
    amount = 0.0 if newest.remaining_capacity == 0 else newest.max_spend_usd
    return LimitDecision(
        amount, kind, newest.limit_id, reason=newest.reason,
        unit_value_usd=_number(r"contribution (?:is )?\$(\d+(?:\.\d+)?)", newest.reason) if kind == "finance" else None,
        tests=parse_test_options(newest.reason, newest.reported_on) if kind == "test_terms" else (),
    )
