import subprocess
import sys

import pytest

import main
from agent import config


def test_help_runs():
    result = subprocess.run([sys.executable, str(config.CODE_DIR / "main.py"), "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert "--cases" in result.stdout and "--sample" in result.stdout and "--no-llm" in result.stdout


def test_select_cases(store):
    assert len(main.select_cases(store, None, False)) == 500
    assert len(main.select_cases(store, None, True)) == 37
    assert main.select_cases(store, ["case_01"], False) == ["case_01"]
    with pytest.raises(SystemExit):
        main.select_cases(store, ["nope"], False)


def test_only_a_full_run_writes_the_root_output_csv():
    assert main.output_path(None, False) == config.OUTPUT_CSV
    assert main.output_path(None, True) == config.DEBUG_OUTPUT_CSV
    assert main.output_path(["case_01"], False) == config.DEBUG_OUTPUT_CSV
    assert config.DEBUG_OUTPUT_CSV.parent == config.CODE_DIR / "cache"



def test_out_and_traces_options_redirect_the_run(tmp_path, monkeypatch):
    out, traces = tmp_path / "rows.csv", tmp_path / "t"
    monkeypatch.setattr("sys.argv", ["main.py", "--no-llm", "--cases", "case_01", "--out", str(out), "--traces", str(traces)])
    main.main()
    assert out.exists() and (traces / "case_01.json").exists()
    assert not (config.CODE_DIR / "traces" / "x").exists()
