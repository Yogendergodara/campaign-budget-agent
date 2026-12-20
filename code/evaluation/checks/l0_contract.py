"""L0: the CSV honours the output contract (header, case coverage, JSON cells, null vs 0, rounding, LF)."""
from __future__ import annotations

import csv
import io
import json
import re

from evaluation.checks.common import Finding, fail, is_number, is_rounded, warn

COLUMNS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")
JSON_COLUMNS = tuple(c for c in COLUMNS if c.endswith("_json"))
STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
NULL_STATUSES = {"pending", "unavailable"}
MAX_SENTENCES = 5


def read_file(raw: bytes, expected_ids: list[str]) -> tuple[dict[str, dict], list[Finding], dict[str, list[Finding]]]:
    """Rows by case id, file-level findings, and findings that belong to one case (missing or repeated rows)."""
    file_findings: list[Finding] = []
    if b"\r" in raw:
        file_findings.append(fail("L0", "line endings", "the file contains CR characters (LF only is allowed)"))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {}, file_findings + [fail("L0", "encoding", "the file is not valid UTF-8")], {}
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        file_findings.append(fail("L0", "header", f"header is {reader.fieldnames}, expected {list(COLUMNS)}"))
    rows: dict[str, dict] = {}
    per_case: dict[str, list[Finding]] = {}
    for row in reader:
        case_id = row.get("case_id", "")
        if case_id in rows:
            per_case.setdefault(case_id, []).append(fail("L0", "case coverage", "the case has more than one row"))
        elif case_id not in expected_ids:
            file_findings.append(fail("L0", "case coverage", f"unexpected row for {case_id!r}"))
        else:
            rows[case_id] = row
    for case_id in expected_ids:
        if case_id not in rows:
            per_case.setdefault(case_id, []).append(fail("L0", "case coverage", "no row for this case"))
    return rows, file_findings, per_case


def _status_value(label: str, block: dict) -> list[Finding]:
    value, status = block.get("value"), block.get("status")
    if status not in STATUSES:
        return [fail("L0", "status", f"{label}: status {status!r} is not allowed")]
    out = []
    if (status in NULL_STATUSES) != (value is None):
        out.append(fail("L0", "null vs 0", f"{label}: value {value!r} does not fit status {status}"))
    if value is not None and not is_rounded(value):
        out.append(fail("L0", "rounding", f"{label}: value {value!r} is not a number rounded to 2 places"))
    return out


def _metric(i: int, m: dict) -> list[Finding]:
    label = f"decision_metrics[{i}]"
    need = ("ad_variant_id", "scope", "primary", "secondary")
    if any(k not in m for k in need) or "scope_id" not in m["scope"]:
        return [fail("L0", "fields", f"{label}: needs {need} and scope.scope_id")]
    out = _status_value(f"{label}.primary", m["primary"]) + _status_value(f"{label}.secondary", m["secondary"])
    sec = m["secondary"]
    if any(k not in sec for k in ("name", "unit", "operator", "limit", "meets_limit")) or sec["operator"] not in ("<=", ">="):
        out.append(fail("L0", "fields", f"{label}.secondary: needs name, unit, operator, limit, meets_limit"))
    elif (sec["status"] == "confirmed") != isinstance(sec["meets_limit"], bool):
        out.append(fail("L0", "null vs 0", f"{label}.secondary: meets_limit {sec['meets_limit']!r} does not fit {sec['status']}"))
    if m.get("spend_usd") is not None and not is_rounded(m["spend_usd"]):
        out.append(fail("L0", "rounding", f"{label}: spend_usd {m['spend_usd']!r} is not rounded to 2 places"))
    return out


def _comparison(i: int, c: dict) -> list[Finding]:
    label = f"comparisons[{i}]"
    if c.get("status") not in ("analyzed", "proposed"):
        return [fail("L0", "fields", f"{label}: status {c.get('status')!r} is not analyzed or proposed")]
    out = []
    if (c["status"] == "analyzed") != isinstance(c.get("comparison_id"), str):
        out.append(fail("L0", "fields", f"{label}: comparison_id {c.get('comparison_id')!r} does not fit status {c['status']}"))
    for key in ("arms", "varied", "held_fixed"):
        value = c.get(key)
        if not (isinstance(value, list) and value and all(isinstance(x, str) and x for x in value)):
            out.append(fail("L0", "fields", f"{label}.{key}: must be a non-empty list of strings"))
    text_key = "finding" if c["status"] == "analyzed" else "decision_rule"
    if not (isinstance(c.get(text_key), str) and c[text_key].strip()):
        out.append(fail("L0", "fields", f"{label}: {text_key} is missing"))
    if "fits_budget" in c and not (isinstance(c["fits_budget"], bool) and is_number(c.get("estimated_cost_usd"))
                                   and is_number(c.get("available_for_test_usd"))):
        out.append(fail("L0", "fields", f"{label}: bad test cost fields"))
    return out


def _simple(cells: dict) -> list[Finding]:
    out = []
    for i, a in enumerate(cells["allocations_json"]):
        ok = isinstance(a.get("ad_variant_id"), str) and isinstance(a.get("scope"), dict) and "scope_id" in a["scope"]
        if not ok or not is_number(a.get("allocation_usd")) or a["allocation_usd"] <= 0:
            out.append(fail("L0", "fields", f"allocations[{i}]: needs ad_variant_id, scope.scope_id and allocation_usd > 0"))
        elif not is_rounded(a["allocation_usd"]):
            out.append(fail("L0", "rounding", f"allocations[{i}]: {a['allocation_usd']!r} is not rounded to 2 places"))
    for i, c in enumerate(cells["creative_recommendations_json"]):
        if not (c.get("element") and c.get("proposed_change") and "ad_variant_id" in c):
            out.append(fail("L0", "fields", f"creative[{i}]: needs ad_variant_id, element and proposed_change"))
    for i, e in enumerate(cells["evidence_refs_json"]):
        if not (e.get("source_id") and e.get("detail")):
            out.append(fail("L0", "fields", f"evidence_refs[{i}]: needs source_id and detail"))
    return out


def check_row(row: dict) -> tuple[list[Finding], dict | None, str]:
    """Findings for one row, its parsed JSON cells (None if a cell does not parse), and a one-line note."""
    missing = [c for c in COLUMNS if row.get(c) is None]
    if missing:
        return [fail("L0", "fields", f"the row has no value for {missing}")], None, "row is incomplete"
    findings, cells = [], {}
    for column in JSON_COLUMNS:
        try:
            value = json.loads(row[column])
        except (json.JSONDecodeError, TypeError):
            findings.append(fail("L0", "json", f"{column} is not valid JSON"))
            continue
        if not (isinstance(value, list) and all(isinstance(x, dict) for x in value)):
            findings.append(fail("L0", "json", f"{column} must be an array of objects"))
        elif json.dumps(value, separators=(",", ":"), ensure_ascii=False) != row[column]:
            findings.append(fail("L0", "json", f"{column} is not compact single-line JSON"))
        else:
            cells[column] = value
    try:
        unallocated = json.loads(row["unallocated_budget_usd"])
    except (json.JSONDecodeError, TypeError):
        unallocated = None
    if not is_number(unallocated) or unallocated < 0 or not is_rounded(unallocated):
        findings.append(fail("L0", "fields", f"unallocated_budget_usd {row['unallocated_budget_usd']!r} is not a rounded number >= 0"))
    if len(cells) < len(JSON_COLUMNS):
        return findings, None, "JSON cells do not parse"
    try:
        for i, m in enumerate(cells["decision_metrics_json"]):
            findings += _metric(i, m)
        for i, c in enumerate(cells["comparisons_json"]):
            findings += _comparison(i, c)
        findings += _simple(cells)
    except (KeyError, TypeError, AttributeError) as exc:
        findings.append(fail("L0", "fields", f"malformed object: {exc!r}"))
    rationale = row["rationale"].strip()
    sentences = len(re.findall(r"[.!?](?:\s|$)", rationale))
    if not rationale:
        findings.append(fail("L0", "fields", "the rationale is empty"))
    elif sentences > MAX_SENTENCES:
        findings.append(warn("L0", "rationale length", f"the rationale has {sentences} sentences (2 to 4 asked)"))
    total = sum(len(v) for v in cells.values())
    return findings, cells, f"8 columns, {len(cells)} JSON cells, {total} objects"
