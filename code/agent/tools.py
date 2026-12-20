"""The @tool decorator, the per-case trace recorder and the evidence tools."""
from __future__ import annotations

import functools
import inspect
import json
import time
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from agent import config
from agent.models import ABArm, AdLimit, Delivery, OutcomeView, Scope, SecondaryView, VideoSegment
from agent.store import Store, latest_outcome, latest_secondary, visible_limits

_active: ContextVar[TraceRecorder | None] = ContextVar("active_trace", default=None)


class TraceRecorder:
    """Collects one case's trace. Use as a context manager: the file is written on exit."""

    def __init__(self, case_id: str, trace_dir: Path = config.TRACES_DIR):
        self.trace_dir = trace_dir
        self.data: dict = {
            "case_id": case_id,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool_calls": [],
        }

    def __enter__(self) -> TraceRecorder:
        self._token = _active.set(self)
        return self

    def __exit__(self, *exc_info) -> None:
        _active.reset(self._token)
        self.write()

    def add(self, key: str, value) -> None:
        self.data[key] = value

    def write(self) -> Path:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self.trace_dir / f"{self.data['case_id']}.json"
        text = json.dumps(self.data, ensure_ascii=False, indent=1, default=str)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        return path


def record_llm_call(call: dict) -> None:
    """Append an LLM call (purpose, provider, model, tokens, cache hit) to the active trace, if any."""
    recorder = _active.get()
    if recorder is not None:
        recorder.data.setdefault("llm_calls", []).append(call)


def _returned_ids(result) -> list[str]:
    """The first *_id field of every record in the result (records are dataclasses)."""
    items = result if isinstance(result, (list, tuple)) else [result]
    ids = []
    for item in items:
        if is_dataclass(item):
            id_fields = [f.name for f in fields(item) if f.name.endswith("_id")]
            if id_fields and getattr(item, id_fields[0]) is not None:
                ids.append(getattr(item, id_fields[0]))
    return ids


def tool(fn):
    """Record {tool, args, returned, ms} in the active trace. Without a trace it is a no-op."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        recorder = _active.get()
        if recorder is None:
            return fn(*args, **kwargs)
        started = time.perf_counter()
        result = fn(*args, **kwargs)
        bound = signature.bind(*args, **kwargs).arguments
        recorder.data["tool_calls"].append({
            "tool": fn.__name__,
            "args": {k: v for k, v in bound.items() if k != "store"},
            "returned": _returned_ids(result),
            "ms": round((time.perf_counter() - started) * 1000, 2),
        })
        return result

    return wrapper


@tool
def get_case_scopes(store: Store, case_id: str) -> list[Scope]:
    return store.scopes_by_case.get(case_id, [])


@tool
def get_deliveries(store: Store, scope_ids: list[str], as_of: date) -> list[Delivery]:
    return [d for s in scope_ids for d in store.deliveries_by_scope.get(s, ()) if d.delivery_date <= as_of]


@tool
def get_outcomes(store: Store, delivery_id: str, event: str, as_of: date) -> OutcomeView:
    return latest_outcome(store, delivery_id, event, as_of)


@tool
def get_secondary(store: Store, delivery_id: str, metric: str, as_of: date,
                  settled_only: bool = False) -> SecondaryView:
    return latest_secondary(store, delivery_id, metric, as_of, settled_only)


@tool
def get_ab_test(store: Store, comparison_id: str) -> list[ABArm]:
    return store.ab_by_comparison.get(comparison_id, [])


@tool
def get_video_segments(store: Store, delivery_id: str, as_of: date) -> list[VideoSegment]:
    return [v for v in store.segments_by_delivery.get(delivery_id, ()) if v.reported_on <= as_of]


@tool
def get_ad_limits(store: Store, scope_id: str, ad_id: str, as_of: date) -> list[AdLimit]:
    return visible_limits(store, scope_id, ad_id, as_of)
