"""Read-only dataset loader and as_of-aware evidence lookups.

Every lookup takes `as_of` and never returns a record reported after it.
"""
from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable

from agent.models import (
    ABArm, Ad, AdLimit, Brief, Delivery, OutcomeReport, OutcomeView, Request,
    Scope, SecondaryReport, SecondaryView, VideoSegment,
)

_DATE_COLUMNS = {
    "delivery_date", "reported_on", "settles_on", "effective_on", "as_of", "decision_deadline",
}
_CAMPAIGN_ID = re.compile(r"\*\*Campaign ID\*\*\s*`(campaign_\d+)`")
_SEGMENT_SELECT = (
    "segment_report_id, delivery_id, segment_start_ms AS start_ms, segment_end_ms AS end_ms, "
    "playbacks_at_start, playbacks_at_end, cta_clicks, reported_on"
)


@dataclass
class Store:
    requests: dict[str, Request]
    sample_ids: frozenset[str]
    scope: dict[str, Scope]
    scopes_by_case: dict[str, list[Scope]]
    delivery: dict[str, Delivery]
    deliveries_by_scope: dict[str, list[Delivery]]
    outcomes_by_delivery: dict[str, list[OutcomeReport]]
    secondary_by_delivery: dict[str, list[SecondaryReport]]
    limits_by_scope_ad: dict[tuple[str, str], list[AdLimit]]
    ab_by_comparison: dict[str, list[ABArm]]
    ab_by_delivery: dict[str, list[ABArm]]
    segments_by_delivery: dict[str, list[VideoSegment]]
    ad: dict[str, Ad]
    brief: dict[str, Brief]


def _group(items: Iterable, key: Callable) -> dict:
    groups: dict = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return groups


def _parse_dates(row: dict) -> dict:
    return {k: date.fromisoformat(v) if k in _DATE_COLUMNS and v else v for k, v in row.items()}


def _load_table(dataset_dir: Path, table: str, cls: type, select: str = "*") -> list:
    uri = (dataset_dir / f"{table}.sqlite").as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [cls(**_parse_dates(dict(r))) for r in con.execute(f"SELECT {select} FROM {table}")]
    finally:
        con.close()


def _number(text: str) -> float | None:
    return float(text) if text else None


def _request(row: dict) -> Request:
    return Request(
        **{k: row[k] for k in (
            "case_id", "campaign_id", "question", "objective", "success_event",
            "secondary_metric", "secondary_operator")},
        as_of=date.fromisoformat(row["as_of"]),
        decision_deadline=date.fromisoformat(row["decision_deadline"]),
        budget_usd=float(row["budget_usd"]),
        outcome_value_usd=_number(row["outcome_value_usd"]),
        incentive_cost_usd=_number(row["incentive_cost_usd"]),
        secondary_limit_pct=float(row["secondary_limit_pct"]),
    )


def _load_requests(path: Path) -> list[Request]:
    with path.open(encoding="utf-8", newline="") as f:
        return [_request(row) for row in csv.DictReader(f)]


def _load_briefs(brief_dir: Path) -> dict[str, Brief]:
    briefs = {}
    for path in sorted(brief_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = _CAMPAIGN_ID.search(text)
        if match is None:
            raise ValueError(f"no Campaign ID line in {path.name}")
        briefs[match.group(1)] = Brief(match.group(1), path.stem, text)
    return briefs


def load_store(dataset_dir: Path) -> Store:
    scored = _load_requests(dataset_dir / "marketing_requests.csv")
    samples = _load_requests(dataset_dir / "sample_marketing_requests.csv")
    scopes = _load_table(dataset_dir, "case_scopes", Scope)
    deliveries = _load_table(dataset_dir, "delivery_report", Delivery)
    limits = _load_table(dataset_dir, "ad_limits", AdLimit)
    ab_arms = _load_table(dataset_dir, "ab_tests", ABArm)
    return Store(
        requests={r.case_id: r for r in scored + samples},
        sample_ids=frozenset(r.case_id for r in samples),
        scope={s.scope_id: s for s in scopes},
        scopes_by_case=_group((s for s in scopes if s.case_id), lambda s: s.case_id),
        delivery={d.delivery_id: d for d in deliveries},
        deliveries_by_scope=_group(deliveries, lambda d: d.scope_id),
        outcomes_by_delivery=_group(
            _load_table(dataset_dir, "outcome_reports", OutcomeReport), lambda o: o.delivery_id),
        secondary_by_delivery=_group(
            _load_table(dataset_dir, "secondary_reports", SecondaryReport), lambda s: s.delivery_id),
        limits_by_scope_ad=_group(limits, lambda x: (x.scope_id, x.ad_id)),
        ab_by_comparison=_group(ab_arms, lambda a: a.comparison_id),
        ab_by_delivery=_group(ab_arms, lambda a: a.delivery_id),
        segments_by_delivery=_group(
            _load_table(dataset_dir, "video_segment_metrics", VideoSegment, _SEGMENT_SELECT),
            lambda v: v.delivery_id),
        ad={a.ad_id: a for a in _load_table(dataset_dir, "ads", Ad)},
        brief=_load_briefs(dataset_dir / "campaign_briefs"),
    )


def _newest_visible(reports: Iterable, as_of: date):
    visible = [r for r in reports if r.reported_on <= as_of]
    return max(visible, key=lambda r: r.reported_on, default=None)


def latest_outcome(store: Store, delivery_id: str, event: str, as_of: date) -> OutcomeView:
    """Newest snapshot with reported_on <= as_of. NULL count is pending, never zero."""
    reports = (o for o in store.outcomes_by_delivery.get(delivery_id, ()) if o.event == event)
    report = _newest_visible(reports, as_of)
    if report is None:
        return OutcomeView(None, "unavailable", None, None)
    status = "confirmed" if report.count is not None else "pending"
    return OutcomeView(report.count, status, report.report_id, report.settles_on)


def latest_secondary(store: Store, delivery_id: str, metric: str, as_of: date,
                     settled_only: bool = False) -> SecondaryView:
    """Newest snapshot with reported_on <= as_of. NULL numerator is pending, never zero.

    With settled_only, pending snapshots are skipped and the newest settled one is used.
    """
    reports = (s for s in store.secondary_by_delivery.get(delivery_id, ())
               if s.metric == metric and (not settled_only or s.numerator is not None))
    report = _newest_visible(reports, as_of)
    if report is None:
        return SecondaryView(None, None, "unavailable", None, None)
    status = "confirmed" if report.numerator is not None else "pending"
    return SecondaryView(
        report.numerator, report.denominator, status, report.report_id, report.settles_on)


def visible_limits(store: Store, scope_id: str, ad_id: str, as_of: date) -> list[AdLimit]:
    """Limits with reported_on AND effective_on <= as_of, newest first (index 0 wins)."""
    rows = [
        limit for limit in store.limits_by_scope_ad.get((scope_id, ad_id), ())
        if limit.reported_on <= as_of and limit.effective_on <= as_of
    ]
    return sorted(rows, key=lambda x: (x.reported_on, x.effective_on), reverse=True)
