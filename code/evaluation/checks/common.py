"""Shared result types and small helpers for the evaluator's check levels."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Finding:
    level: str  # "L0".."L3"
    check: str  # short name, used in the summary table
    severity: str  # "FAIL" or "WARN"
    message: str


@dataclass
class CaseReport:
    case_id: str
    findings: list[Finding] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)  # level -> one line saying what was verified

    @property
    def verdict(self) -> str:
        severities = {f.severity for f in self.findings}
        return "FAIL" if "FAIL" in severities else "WARN" if "WARN" in severities else "PASS"


@dataclass
class Index:
    """Raw rows by id, built once from the store, so every cited id can be looked up."""
    outcome: dict
    secondary: dict
    limit: dict
    segment: dict
    scope_of_delivery: dict


def build_index(store) -> Index:
    return Index(
        outcome={r.report_id: r for v in store.outcomes_by_delivery.values() for r in v},
        secondary={r.report_id: r for v in store.secondary_by_delivery.values() for r in v},
        limit={r.limit_id: r for v in store.limits_by_scope_ad.values() for r in v},
        segment={r.segment_report_id: r for v in store.segments_by_delivery.values() for r in v},
        scope_of_delivery={d.delivery_id: d.scope_id for d in store.delivery.values()},
    )


@dataclass
class CaseCtx:
    """Everything one case's checks need."""
    case_id: str
    req: object  # agent.models.Request (a plain record)
    store: object
    index: Index
    row: dict | None = None
    cells: dict | None = None
    trace: dict | None = None


def fail(level: str, check: str, message: str) -> Finding:
    return Finding(level, check, "FAIL", message)


def warn(level: str, check: str, message: str) -> Finding:
    return Finding(level, check, "WARN", message)


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_rounded(x) -> bool:
    return is_number(x) and abs(x - round(x, 2)) < 1e-12
