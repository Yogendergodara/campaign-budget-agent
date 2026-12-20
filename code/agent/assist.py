"""Guarded LLM assists. Each answer is checked against the data, and a failed check means no answer.

The LLM may fill spec fields the regex left unknown and break a tie between equally good ads. It never changes
a number, and it never invents a value: every returned value must appear in the question or limit text, or be one
of the tied ads with a quote that appears in that ad's own copy or description.
"""
from __future__ import annotations

import json

from pydantic import BaseModel

from agent.llm import LLM, LLMError, QuotaExhausted
from agent.media import MediaDescription, description_text
from agent.models import Ad, Request
from agent.spec import QuestionSpec


class SpecFill(BaseModel):
    min_confirmed_outcomes: int | None = None
    reference_delivery_id: str | None = None
    required_creative: str | None = None
    claim_metric: str | None = None
    followup_if_zero_ad: str | None = None


class TieChoice(BaseModel):
    ad_id: str
    quote: str  # words copied from the chosen ad's copy, call to action, media name or description


_SPEC_SYSTEM = (
    "You extract fields from a marketing request. Fill only the fields you are asked for, copying the value "
    "exactly as written in the request or the limit text. Use null when the text does not state it. Reply with JSON."
)
_TIE_SYSTEM = (
    "Two or more ads match a placement requirement equally well by keywords. Pick the one that satisfies it best, "
    "using only the ad copy, call to action, media file name and media description given. Reply with JSON: the ad_id "
    "and a quote copied word for word from that ad's copy, call to action, media name or media description."
)


def _appears(value, text: str) -> bool:
    return str(value).strip().lower() in text.lower()


def fill_unknown(llm: LLM, spec: QuestionSpec, req: Request, limit_text: str) -> QuestionSpec:
    """T31: ask for the unknown scalar fields only, and keep a value only if the question or limit text contains it."""
    wanted = [f for f in spec.unknown_fields if f in SpecFill.model_fields]
    if not wanted:
        return spec
    ask = json.dumps({"request": req.question, "limit_text": limit_text, "fields": wanted})
    try:
        answer = llm.structured(purpose="spec", system=_SPEC_SYSTEM, user=ask, schema=SpecFill, max_tokens=300).value
    except QuotaExhausted:
        raise
    except LLMError:
        return spec
    source = f"{req.question} {limit_text}"
    kept = {f: v for f in wanted if (v := getattr(answer, f)) is not None and _appears(v, source)}
    return spec.model_copy(update=kept | {"unknown_fields": [f for f in spec.unknown_fields if f not in kept]})


def break_tie(llm: LLM, requirement: str, tied: list[Ad], described: dict[str, MediaDescription | None]) -> str | None:
    """A15: choose between the tied ads only. The quote must come from the chosen ad, or the answer is rejected."""
    def facts(ad: Ad) -> dict:
        d = described.get(ad.ad_id)
        return {"ad_id": ad.ad_id, "copy": ad.ad_copy, "cta": ad.cta, "media_file": ad.media_path.rsplit("/", 1)[-1],
                "media_description": d.model_dump() if d else None}
    ask = json.dumps({"requirement": requirement, "ads": [facts(a) for a in tied]})
    try:
        pick = llm.structured(purpose="creative_tiebreak", system=_TIE_SYSTEM, user=ask, schema=TieChoice,
                              max_tokens=300).value
    except QuotaExhausted:
        raise
    except LLMError:
        return None
    ad = next((a for a in tied if a.ad_id == pick.ad_id), None)
    if ad is None or len(pick.quote.strip()) < 3:
        return None
    d = described.get(ad.ad_id)
    haystack = " ".join([ad.ad_copy or "", ad.cta or "", ad.media_path.rsplit("/", 1)[-1], description_text(d) if d else ""])
    return ad.ad_id if _appears(pick.quote, haystack) else None
