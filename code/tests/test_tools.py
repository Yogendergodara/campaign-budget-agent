import json

from agent.store import Store
from agent.tools import TraceRecorder, tool


@tool
def get_case_scopes(store: Store, case_id: str):
    return store.scopes_by_case[case_id]


def test_tool_call_is_traced_and_file_written(store, tmp_path):
    with TraceRecorder("case_01", tmp_path) as trace:
        scopes = get_case_scopes(store, "case_01")
        trace.add("spec", {"family": "x"})
    data = json.loads((tmp_path / "case_01.json").read_text(encoding="utf-8"))
    call = data["tool_calls"][0]
    assert call["tool"] == "get_case_scopes"
    assert call["args"] == {"case_id": "case_01"}
    assert call["returned"] == [s.scope_id for s in scopes]
    assert call["ms"] >= 0
    assert data["case_id"] == "case_01" and data["spec"] == {"family": "x"}


def test_tool_without_recorder_just_runs(store, tmp_path):
    assert len(get_case_scopes(store, "case_01")) == 2
    assert list(tmp_path.iterdir()) == []


def test_trace_file_uses_lf_endings(tmp_path):
    with TraceRecorder("case_09", tmp_path):
        pass
    assert b"\r" not in (tmp_path / "case_09.json").read_bytes()
