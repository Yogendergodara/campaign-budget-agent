"""Question parser: regex extractors fill a QuestionSpec.

Each extractor has a loose trigger and a strict extraction. A trigger that fires without a
successful extraction puts the field name into `unknown_fields` (for the guarded LLM fallback).
"""
from __future__ import annotations

import re
from datetime import date
from typing import Callable, Literal

from pydantic import BaseModel

from agent.models import BookingOption, Leg, Request, TestTerms

Family = Literal[
    "ALLOCATE", "BENCHMARK", "CREDIT_EDIT", "DECK_CHECK", "CAPACITY", "REVISE_TEST",
    "PLACEMENT_REVIEW", "SINGLE_BLOCK", "NET_VALUE_TERMS", "TEST_PRICED",
]

_BLOCK = r"complete block|no partial block|full-budget alternatives|book just one \w+ block"
# First match wins. The default (no match) is ALLOCATE and is reported as an unknown field.
_FAMILIES: list[tuple[Family, str]] = [
    ("SINGLE_BLOCK", _BLOCK),
    ("NET_VALUE_TERMS", r"signed contribution"),
    ("BENCHMARK", r"reference extract|usable benchmark|Can we use .{1,40} to set"),
    ("PLACEMENT_REVIEW", r"placement approval requires|under the placement review|which existing ad can we fund"),
    ("TEST_PRICED", r"(?:per|for each) arm|setup fee|price the|\bsigned (?:\w+ )?quote\b|"
                    r"(?:result|settle|report) by|by the \w+ \d+ readout"),
    ("REVISE_TEST", r"whether to revise|follow-up creative test"),
    ("DECK_CHECK", r"performance deck|ranks? (?:ads )?by|final result disagree|volume leader|install leader"),
    ("CREDIT_EDIT", r"credits a single creative edit|review the A/B report|completed (?:comparison|trial|test)"
                    r"|(?:A/B|experiment|assignment) (?:result|readout|audit)|proposed creative edit|the comparison"
                    r"|experiment|readout|\blift\b|opening[- ]line|assignment|delivery blocks"),
    ("PLACEMENT_REVIEW", r"inventory|hand-?off|placement note|placement approval|clearance|sign-?off|bookable"
                         r"|which (?:image|version|supplied ad|paid unit|existing version)|brief for one new"
                         r"|signed (?:render|creative)|production (?:note|rule)|can be reserved|actual (?:art|footage|shoe|product image)"),
    ("CAPACITY", r"shared cap|additional spend|how many dollars|\$\d[\d,.]* left"),
    ("ALLOCATE", r"where would the next spend|creative earns the next|commit the last|how should we split|"
                 r"where should the next|audit|quality floor|lowest cost per|minimi[sz]e cost|rank (?:ads )?(?:that|on)"
                 r"|build tomorrow|reserve the ad|rollout decision|authori[sz]ing spend|spend only if"),
]
_MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
_MONTHS = {name: i for i, name in enumerate(_MONTH.split("|"), start=1)}
_MONEY = r"\$(\d+(?:\.\d+)?)"
_ASKS_TEST = (r"\b(?:propose|recommend|suggest|specify|design|draft|sketch|write|give|state|describe|outline|define)\b"
              r"[^.?!]{0,70}\b(?:test|experiment|comparison|A/B|edit|opening|follow-up|rerun|sentence|line)\b"
              r"|follow-up (?:creative )?test|\bA/B (?:test|design)\b|controlled (?:next )?test|next (?:test|edit)"
              r"|clean (?:comparison|next)|isolat|test (?:slot|design)|price the|how would you test"
              r"|test the second variant|test one|testable|\b(?:run|launch)\b[^.?!]{0,40}\b(?:test|experiment)\b")


class SharedCap(BaseModel):
    ad_ids: list[str]
    amount_usd: float


class QuestionSpec(BaseModel):
    family: Family
    allocation_mode: Literal["greedy", "single_block", "options"] = "greedy"
    secondary_snapshot: Literal["latest", "settled"] = "latest"  # which secondary snapshot the gate reads
    asks_test: bool = False
    peer_idea: bool = False  # the question asks for an idea from a peer creative
    booking_options: list[BookingOption] = []
    market_rate_cap_pct: float | None = None  # per-market cap on the secondary rate (booking options)
    per_ad_value_usd: dict[str, float] = {}
    min_confirmed_outcomes: int | None = None
    project_floor: bool = False
    excluded_regions: list[str] = []
    reference_delivery_id: str | None = None
    required_creative: str | None = None
    claim_metric: str | None = None
    test: TestTerms | None = None
    shared_cap: SharedCap | None = None
    followup_if_zero_ad: str | None = None
    sub_questions: list[str] = []
    unknown_fields: list[str] = []


def _first(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, re.I)
    return match.group(1) if match else None


def month_day(month: str, day: str, as_of: date) -> date:
    """A date written without a year is the first such date on or after as_of."""
    result = date(as_of.year, _MONTHS[month.capitalize()], int(day))
    return result if result >= as_of else result.replace(year=as_of.year + 1)


def _min_outcomes(text: str, as_of: date) -> int | None:
    found = _first(r"at least (\d+) confirmed outcomes", text)
    return int(found) if found else None


def _claim(text: str, as_of: date) -> str | None:
    """The claimed metric as words. A deck claim keeps the word 'deck' so it can match the deck's own event."""
    deck = _first(r"deck credits one creative for (.+?)\.(?:\s|$)", text)
    return (f"deck credits {deck}" if deck else None
            or _first(r"why (.+?) and the final result disagree", text)
            or _first(r"ranks? (?:ads )?by (\w+)", text))


def _per_ad_values(text: str, as_of: date) -> dict[str, float]:
    match = re.search(r"signed contribution terms published and effective on (\d{4}-\d{2}-\d{2}) are (.+?)\.(?:\s|$)",
                      text, re.I)
    if not match or date.fromisoformat(match.group(1)) > as_of:
        return {}
    pairs = re.findall(_MONEY + r"(?: per qualifying \w+)? for (ad_\d+)", match.group(2))
    return {ad: float(value) for value, ad in pairs}


def _shared_cap(text: str, as_of: date) -> SharedCap | None:
    ads = re.search(r"shared cap covers (ad_\d+) and (ad_\d+) together", text, re.I)
    dated = [(date.fromisoformat(d), float(v)) for d, v in re.findall(
        r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is|will be) " + _MONEY, text, re.I)]
    effective = [x for x in dated if x[0] <= as_of]
    if not ads or not effective:
        return None
    return SharedCap(ad_ids=list(ads.groups()), amount_usd=max(effective)[1])


def _test_terms(text: str, as_of: date) -> TestTerms | None:
    per_arm = _first(_MONEY + r"(?: of media)?[ -](?:per|for each)[ -]arm", text)
    fee = _first(r"one-time " + _MONEY + r" setup fee", text)
    deadline = re.search(r"\b(?:by|on)(?: the)? (" + _MONTH + r") (\d{1,2})\b", text)
    if not (per_arm or fee or deadline):
        return None
    return TestTerms(
        per_arm_usd=float(per_arm) if per_arm else None,
        one_time_fee_usd=float(fee) if fee else None,
        result_by=month_day(deadline.group(1), deadline.group(2), as_of) if deadline else None,
    )


def _booking_options(text: str, as_of: date) -> list[BookingOption]:
    """Fixed options such as 'Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 installs
    with 3 expected uninstalls' and a two-market bundle that states its uninstalls per market."""
    options = [BookingOption(name, (Leg(ad, city, float(spend), int(orders), int(bad), int(base)),)) for
               name, spend, ad, city, orders, base, bad in re.findall(
                   r"([A-Z][\w -]*?): spend " + _MONEY + r" on (ad_\d+) in (\w+) for (\d+) qualifying orders "
                   r"from (\d+) installs with (\d+) expected uninstalls?", text)]
    bundle = re.search(r"([A-Z][\w -]*?): spend " + _MONEY + r" on (\w+) (ad_\d+) for (\d+) qualifying orders and "
                       + _MONEY + r" on (\w+) (ad_\d+) for (\d+)\b", text)
    rates = re.search(r"projects (\d+) uninstalls? from (\d+) (\w+) installs and (\d+) from (\d+) (\w+) installs", text)
    if bundle and rates and [bundle[3], bundle[7]] == [rates[3], rates[6]]:
        first = Leg(bundle[4], bundle[3], float(bundle[2]), int(bundle[5]), int(rates[1]), int(rates[2]))
        second = Leg(bundle[8], bundle[7], float(bundle[6]), int(bundle[9]), int(rates[4]), int(rates[5]))
        options.append(BookingOption(bundle[1], (first, second)))
    return options


def _snapshot_mode(text: str, as_of: date) -> str | None:
    if re.search(r"settled historical secondary rate", text, re.I):
        return "settled"
    return "latest" if re.search(r"latest published snapshot", text, re.I) else None


def _regions(text: str, as_of: date) -> list[str]:
    return re.findall(r"(?:^|[.!?]\s+)([A-Z][\w'-]*(?: [A-Z][\w'-]*)*) is closed for this buy", text)


# field name -> (trigger, extractor). The trigger is deliberately looser than the extractor.
_EXTRACTORS: dict[str, tuple[str, Callable]] = {
    "min_confirmed_outcomes": (r"at least .{0,12}confirmed", _min_outcomes),
    "reference_delivery_id": (r"reference (?:extract|delivery)",
                              lambda t, d: _first(r"(delivery_\d+) as the reference", t)),
    "required_creative": (r"placement approval requires",
                          lambda t, d: _first(r"requires the shipped creative to use (.+?)\.(?:\s|$)", t)),
    "claim_metric": (r"deck credits|final result disagree|ranks? (?:ads )?by|volume leader|install leader", _claim),
    "per_ad_value_usd": (r"signed contribution terms published", _per_ad_values),
    "shared_cap": (r"shared cap", _shared_cap),
    "followup_if_zero_ad": (r"only if .{0,60}\bzero",
                            lambda t, d: _first(r"test for (ad_\d+) only if", t)),
    "excluded_regions": (r"closed for this buy", _regions),
    "booking_options": (r"fixed booking options", _booking_options),
    "market_rate_cap_pct": (r"cap in every funded market",
                            lambda t, d: float(_first(r"(\d+(?:\.\d+)?)% \w+ cap in every funded market", t) or 0) or None),
    "secondary_snapshot": (r"settled historical secondary rate|latest published snapshot", _snapshot_mode),
    "test": (r"[ -](?:per|for each)[ -]arm|setup fee|\b(?:by|on)(?: the)? (?:" + _MONTH + r") \d", _test_terms),
}
_SUB_QUESTIONS = {
    "pooled_cpo": r"one cost-per-[\w-]+ figure",
    "headroom": r"still have room|another dollar|more dollar",
}


def _mode(text: str, fields: dict) -> str:
    if fields.get("booking_options"):
        return "options"
    return "single_block" if re.search(_BLOCK, text, re.I) else "greedy"


def classify_family(text: str) -> Family | None:
    return next((family for family, pattern in _FAMILIES if re.search(pattern, text, re.I)), None)


def parse_question(req: Request) -> QuestionSpec:
    text, unknown = req.question, []
    fields: dict = {}
    for name, (trigger, extract) in _EXTRACTORS.items():
        if not re.search(trigger, text, re.I):
            continue
        value = extract(text, req.as_of)
        if value in (None, {}, []):
            unknown.append(name)
        else:
            fields[name] = value
    family = classify_family(text)
    if family is None:
        unknown.append("family")
    return QuestionSpec(
        family=family or "ALLOCATE",
        allocation_mode=_mode(text, fields),
        asks_test=bool(re.search(_ASKS_TEST, text, re.I)),
        peer_idea=bool(re.search(r"peer creative|Can we use .{1,40} to set|peer(?:'s|\u2019s)? (?:ad|creative)", text, re.I)),
        project_floor=bool(re.search(r"round(?:ing|ed)? (?:the projected count )?down", text, re.I)),
        sub_questions=[name for name, pattern in _SUB_QUESTIONS.items() if re.search(pattern, text, re.I)],
        unknown_fields=unknown,
        **fields,
    )
