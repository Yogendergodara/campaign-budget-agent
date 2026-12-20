"""Record types for the dataset and the as_of-aware evidence views."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

Status = Literal["confirmed", "pending", "unavailable"]


@dataclass(frozen=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


@dataclass(frozen=True)
class Scope:
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: int | None
    max_spend_usd: float | None


@dataclass(frozen=True)
class Delivery:
    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    ad_id: str


@dataclass(frozen=True)
class OutcomeReport:
    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None
    reported_on: date
    settles_on: date | None
    measurement_definition: str | None


@dataclass(frozen=True)
class SecondaryReport:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: date
    settles_on: date | None


@dataclass(frozen=True)
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: date
    reported_on: date
    reason: str


@dataclass(frozen=True)
class ABArm:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date


@dataclass(frozen=True)
class VideoSegment:
    segment_report_id: str
    delivery_id: str
    start_ms: int
    end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: date


@dataclass(frozen=True)
class Ad:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: Literal["campaign", "peer"]
    brand: str


@dataclass(frozen=True)
class Brief:
    campaign_id: str
    name: str
    text: str


@dataclass(frozen=True)
class OutcomeView:
    """Latest visible outcome snapshot. value is None unless status is confirmed."""
    value: int | None
    status: Status
    report_id: str | None
    settles_on: date | None


@dataclass(frozen=True)
class SecondaryView:
    """Latest visible secondary snapshot. numerator is None unless status is confirmed."""
    numerator: int | None
    denominator: int | None
    status: Status
    report_id: str | None
    settles_on: date | None


@dataclass(frozen=True)
class TestTerms:
    """Priced A/B test terms, from the question or from a test_terms limit row. None = not stated."""
    per_arm_usd: float | None = None
    one_time_fee_usd: float | None = None
    required_per_arm: int | None = None
    available_per_arm: int | None = None
    per_day: int | None = None
    review_days: int | None = None
    result_by: date | None = None
    total_usd: float | None = None  # a quote priced as one total for the whole test
    start: date | None = None  # day zero of the result-date count
    name: str | None = None  # label of a quoted option, e.g. "Standard"


@dataclass(frozen=True)
class Leg:
    """One ad purchase inside a booking option, with the counts the plan projects for it."""
    ad_id: str
    city: str
    spend_usd: float
    orders: int
    uninstalls: int
    installs: int


@dataclass(frozen=True)
class BookingOption:
    """A fixed, all-or-nothing booking option stated in the question."""
    name: str
    legs: tuple[Leg, ...]


@dataclass
class Candidate:
    """One (ad, scope) pair, pooled over its deliveries by summing parts."""
    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    spend: float
    outcomes: int | None
    primary_status: Status
    sec_num: int | None
    sec_den: int | None
    sec_status: Status
    sec_rate_pct: float | None
    meets_limit: bool | None
    score: float | None  # rank key: the lowest score is funded first
    evidence: list[tuple[str, str]]  # (source_id, detail), in first-use order
    net_per_outcome: float | None = None  # unit value net of incentive (net_value objective only)
    projected: float | None = None  # projected outcomes of its block (single-block mode only)
    block_price: float | None = None  # signed price of its block (single-block mode only)
    excluded_reason: str | None = None
