"""Tests for scripts/check_v8_report.py: a number that drifts from its result file is caught."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_v8_report.py"


@pytest.fixture
def check():
    spec = importlib.util.spec_from_file_location("check_v8_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not (module.V8 / "longvol_confirm.json").exists():
        pytest.skip("the V8 results are local only")
    return module


def test_the_report_matches_its_results(check):
    assert check.main() == 0


def test_a_drifted_number_fails(check, tmp_path, monkeypatch):
    report = check.REPORT.read_text()
    source, text = check.facts()[0]
    monkeypatch.setattr(check, "REPORT", tmp_path / "report.md")
    check.REPORT.write_text(report.replace(text, "(drifted)"))
    assert check.main() == 1


def test_percentages_use_a_real_minus_sign(check):
    assert check.pct(-0.0357) == "−3.6%" and check.pct(0.0397) == "+4.0%"
