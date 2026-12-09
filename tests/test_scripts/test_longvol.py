"""Tests for scripts/longvol.py: signal days, the purge, the read cap, the claims, and the locks around the held-out runs."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "longvol.py"


@pytest.fixture
def lv(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("longvol", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, file in (("LEDGER", "ledger.json"), ("REGISTRATION", "registration.json"), ("DEV_RESULT", "dev.json"),
                       ("MODELS", "models")):
        monkeypatch.setattr(module, name, tmp_path / file)
    return module


def test_signal_is_the_last_trading_day_on_or_before_the_third_friday(lv):
    calendar = pd.bdate_range("2014-03-01", "2014-05-31").drop(pd.Timestamp("2014-04-18"))       # Good Friday 2014
    days = lv.monthly_signal_days(calendar)
    assert list(days) == [pd.Timestamp("2014-03-21"), pd.Timestamp("2014-04-17"), pd.Timestamp("2014-05-16")]


def test_purge_drops_rows_whose_label_ends_on_or_after_the_split(lv):
    rows = pd.DataFrame({"expiry_date": pd.to_datetime(["2016-12-16", "2016-12-30", "2017-01-03", "2017-01-20"])})
    assert len(lv.purge(rows, pd.Timestamp("2017-01-03"), "expiry_date")) == 2


def test_development_never_reads_past_2016(lv):
    with pytest.raises(ValueError):
        lv.bounded(pd.Timestamp("2017-01-03"), "develop")
    assert lv.bounded(pd.Timestamp("2016-12-30"), "develop") == pd.Timestamp("2016-12-30")
    assert lv.bounded(pd.Timestamp("2025-04-22"), "test") == pd.Timestamp("2025-04-22")
    with pytest.raises(ValueError):
        lv.bounded(pd.Timestamp("2025-04-23"), "test")


def test_the_script_never_reads_step_6_outputs(lv):
    text = SCRIPT.read_text()
    assert "breadth_predictions" not in text and "trade_trades" not in text and "BREADTH_PREDS" not in text


def test_claims_are_one_sided_and_holm_adjusted(lv):
    rng = np.random.default_rng(0)
    n = 99
    everything = pd.Series(rng.normal(-0.08, 0.15, n))
    book = everything + 0.05 + rng.normal(0, 0.03, n)                     # beats buying everything, still loses money
    loss_ref, loss_cand = rng.normal(1.0, 0.1, 2000), rng.normal(1.0, 0.1, 2000) - 0.02
    dates = np.repeat(pd.bdate_range("2017-01-03", periods=200), 10)
    out = lv.claims(book, everything, loss_cand, loss_ref, dates)
    assert out["T2"]["outcome"] == "CONFIRMED" and out["T1"]["outcome"] == "NOT CONFIRMED"
    assert out["F1"]["outcome"] == "CONFIRMED"
    assert all(out[k]["p_holm"] >= out[k]["p"] for k in out)


def write_registration(lv, tmp_path, files=None):
    files = files or {}
    reg = {"claims": ["T1", "T2", "F1"], "hashes": files}
    lv.REGISTRATION.write_text(json.dumps(reg))
    lv.ledger.record(lv.LEDGER, {"name": lv.REGISTERED, "what": "x", "numbers": {"sha256": lv.sha256(lv.REGISTRATION)}})


def test_a_held_out_run_needs_the_registration_in_the_ledger(lv, tmp_path):
    with pytest.raises(SystemExit):
        lv.check_before(tmp_path, "test")
    lv.REGISTRATION.write_text(json.dumps({"hashes": {}}))
    with pytest.raises(SystemExit):
        lv.check_before(tmp_path, "test")                                  # written but not in the ledger


def test_a_held_out_run_refuses_changed_code(lv, tmp_path):
    target = tmp_path / "code.py"
    target.write_text("a = 1\n")
    write_registration(lv, tmp_path, {str(target): lv.sha256(target)})
    lv.check_before(tmp_path, "test")
    target.write_text("a = 2\n")
    with pytest.raises(SystemExit):
        lv.check_before(tmp_path, "test")


def test_each_held_out_run_starts_once(lv, tmp_path):
    write_registration(lv, tmp_path)
    lv.start(tmp_path, "test")
    assert (tmp_path / lv.MARKERS["test"]).exists()
    assert any(e["name"] == f"{lv.STARTED} test" for e in lv.ledger.read(lv.LEDGER))
    with pytest.raises(SystemExit):
        lv.check_before(tmp_path, "test")
    lv.check_before(tmp_path, "confirm")                                   # the other run is still allowed


def test_scores_named_like_a_feature_keep_one_column(lv):
    frame = pd.DataFrame({"gap252": [0.1, 0.2], "x": [1, 2]})
    out = lv.with_scores(frame, pd.DataFrame({"gap252": [0.1, 0.2], "lgb_ranker": [3.0, 4.0]}))
    assert list(out.columns) == ["gap252", "x", "lgb_ranker"]


def dev_result(lv, tmp_path, code_file):
    lv.MODELS.mkdir()
    (lv.MODELS / "m.txt").write_text("model")
    wf = {"primary_score": "lgb_ranker", "rank_trees": 100, "vol_trees": 100,
          "books": {"lgb_ranker/quintile": {"sd": 0.1, "minus_everything": {"sd": 0.05}}}}
    lv.DEV_RESULT.write_text(json.dumps({"walk_forward": wf, "model_files": {str(lv.MODELS / "m.txt"): lv.sha256(lv.MODELS / "m.txt")},
                                         "code": {str(code_file): lv.sha256(code_file)}}))


def test_register_refuses_code_changed_since_develop(lv, tmp_path):
    code = tmp_path / "code.py"
    code.write_text("a = 1\n")
    dev_result(lv, tmp_path, code)
    code.write_text("a = 2\n")
    with pytest.raises(SystemExit):
        lv.register(None)
    code.write_text("a = 1\n")
    lv.register(None)
    assert json.loads(lv.REGISTRATION.read_text())["hashes"][str(code)] == lv.sha256(code)


def test_register_refuses_once_a_held_out_run_has_started(lv, tmp_path):
    code = tmp_path / "code.py"
    code.write_text("a = 1\n")
    dev_result(lv, tmp_path, code)
    lv.register(None)
    lv.start(tmp_path, "test")
    with pytest.raises(SystemExit):
        lv.register(None)


def test_walk_forward_training_drops_whole_days_with_a_label_in_the_test_year(lv):
    trades = pd.DataFrame({"signal_date": pd.to_datetime(["2015-12-03", "2015-12-03", "2015-12-07", "2015-12-07"]),
                           "expiry_date": pd.to_datetime(["2015-12-31", "2015-12-31", "2015-12-31", "2016-01-15"])})
    kept = lv.training_days(trades, pd.Timestamp("2016-01-01"))
    assert kept["signal_date"].unique().tolist() == [pd.Timestamp("2015-12-03")]


def test_signals_whose_straddle_could_expire_after_the_data_are_dropped(lv):
    days = pd.DatetimeIndex(["2025-02-21", "2025-03-21"])
    assert list(lv.tradable_signal_days(days, "test")) == [pd.Timestamp("2025-02-21")]


def test_a_cohort_that_fits_before_the_data_end_is_kept(lv):
    assert list(lv.tradable_signal_days(pd.DatetimeIndex(["2016-11-18", "2016-12-16"]), "develop")) == [pd.Timestamp("2016-11-18")]
