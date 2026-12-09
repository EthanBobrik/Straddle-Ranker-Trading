"""Tests for scripts/presample_run.py: the member panel, what it counts, the scoring, and the locks around the one blind run."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "presample_run.py"


@pytest.fixture
def run(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("presample_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, file in (("LEDGER", "ledger.json"), ("FREEZE", "presample_freeze.json"), ("RESULT", "presample_result.json"),
                       ("REHEARSAL", "rehearsal.json"), ("BRIDGE", "bridge.json"),
                       ("PREDICTIONS", "presample_predictions.parquet")):
        monkeypatch.setattr(module, name, tmp_path / file)
    monkeypatch.setattr(module.fetch, "registered", lambda: True)
    monkeypatch.setattr(module.fetch, "frozen", lambda: True)
    return module


def returns_of(secid, days, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"date": days, "symbol": secid, "log_return": rng.normal(0, 0.01, len(days))})


def test_rows_are_kept_only_in_member_years_but_har_terms_use_the_whole_series(run):
    days = pd.bdate_range("2000-01-03", "2001-12-31")
    returns = returns_of(7, days)
    iv = pd.DataFrame({"date": days, "symbol": 7, "log_iv21": -2.0})
    universe = pd.DataFrame({"secid": [7], "year": [2001], "rank": [1]})
    panel = run.member_panel(returns, iv, universe, pd.Timestamp("2000-01-03"), pd.Timestamp("2001-12-31"))
    assert set(panel["date"].dt.year) == {2001}
    first = panel.iloc[0]
    assert first["date"] == pd.Timestamp("2001-01-01") and np.isfinite(first["log_rv63"])     # 63 returns of 2000 behind it


def test_rows_after_the_last_day_are_cut_but_their_returns_still_make_targets(run):
    days = pd.bdate_range("2007-10-01", "2008-02-29")
    panel = run.member_panel(returns_of(7, days), pd.DataFrame({"date": days, "symbol": 7, "log_iv21": -2.0}),
                             pd.DataFrame({"secid": [7, 7], "year": [2007, 2008], "rank": [1, 1]}),
                             pd.Timestamp("2007-01-01"), pd.Timestamp("2007-12-31"))
    assert panel["date"].max() == pd.Timestamp("2007-12-31") and panel["target_rv"].notna().iloc[-1]


def test_rows_of_a_security_that_stopped_trading_are_counted(run):
    days = pd.bdate_range("2003-01-01", "2003-12-31")
    returns = pd.concat([returns_of(1, days), returns_of(2, days[:150], seed=1)])
    iv = pd.DataFrame({"date": np.tile(days, 2), "symbol": np.repeat([1, 2], len(days)), "log_iv21": -2.0})
    universe = pd.DataFrame({"secid": [1, 2], "year": [2003, 2003], "rank": [1, 2]})
    panel = run.member_panel(returns, iv, universe, days[0], days[-1])
    counts = run.missing_targets(panel, returns)
    assert counts == {"security_stopped_trading": 21, "end_of_the_data": 21}


def test_share_without_implied_vol_by_year_and_price(run):
    days = pd.bdate_range("2004-12-27", "2005-01-07")                    # 5 days of 2004, 5 of 2005
    prices = pd.DataFrame({"secid": 3, "date": days, "close": [4.0] * 5 + [-60.0] * 5})   # a negative close is a bid/ask midpoint
    universe = pd.DataFrame({"secid": [3, 3], "year": [2004, 2005], "rank": [1, 1]})
    iv = pd.DataFrame({"date": days[5:8], "symbol": 3, "log_iv21": -2.0})
    out = run.missing_iv(prices, {"om_std": iv}, universe, days[0], days[-1])["om_std"]
    assert out["by_year"] == {"2004": 1.0, "2005": 0.4}
    assert out["by_price"]["under 5"] == 1.0 and out["by_price"]["50 to 100"] == 0.4


def synthetic_rows(n_days=1400, symbols=4, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1996-01-02", periods=n_days)
    frames = []
    for s in range(symbols):
        level = rng.normal(-2.0, 0.3, n_days)
        frames.append(pd.DataFrame({"date": days, "symbol": s, "log_rv5": level + rng.normal(0, 0.3, n_days),
                                    "log_rv21": level + rng.normal(0, 0.2, n_days), "log_rv63": level + rng.normal(0, 0.1, n_days),
                                    "abs_r1": np.abs(rng.normal(0, 0.05, n_days)), "log_iv21": level + 0.1 + rng.normal(0, 0.05, n_days),
                                    "target_rv": level + rng.normal(0, 0.1, n_days)}))
    return pd.concat(frames, ignore_index=True)


def test_scoring_uses_the_registered_windows_and_a_better_input_wins(run):
    rows = synthetic_rows()
    scored = run.score(rows, pd.Timestamp("2001-06-01"))
    windows = scored["windows"]
    assert windows[-1][2] == rows["date"].max() and windows[-1][0] == -1
    assert all((end - start).days > 0 for _, start, end in windows)
    claims = scored["claims"]
    assert set(claims) == {"G1", "G2"} and claims["G1"]["gain"] > 0 and claims["G1"]["outcome"] == "CONFIRMED"
    assert claims["G1"]["folds"] == len(windows) - len(scored["skipped_windows"])
    reported = run.compare(scored["preds"])["G1"]
    assert set(reported["dm"]) == {"lags_20", "lags_1.3_sqrt_days"} and len(reported["per_fold"]) == claims["G1"]["folds"]


def test_a_subset_with_too_few_folds_is_reported_not_raised(run):
    rows = synthetic_rows()
    scored = run.score(rows, pd.Timestamp("2001-06-01"))
    out = run.compare(scored["preds"][scored["preds"]["fold"] > -3])
    assert "error" in out["G1"]


def test_the_run_refuses_a_second_start(run):
    run.ledger.record(run.LEDGER, {"name": run.STARTED, "what": "first attempt"})
    with pytest.raises(SystemExit, match="already been started"):
        run.check_before_run(Path("/nowhere"))


def test_the_run_refuses_without_a_registered_frozen_state(run, monkeypatch):
    monkeypatch.setattr(run.fetch, "frozen", lambda: False)
    with pytest.raises(SystemExit, match="not frozen"):
        run.check_before_run(Path("/nowhere"))


def blind_folder(om_dir, drop=None):
    """Empty files named as the blind pull names them (nothing in them is read before the start), and its manifest."""
    for sub, last in (("secprd", "2008-02"), ("stdopd", "2008-02"), ("vsurfd", "2007-12"), ("chain_full", "2007-12"), ("chain_near", "2007-12")):
        for month in pd.period_range("1996-01", last, freq="M"):
            path = om_dir / "presample" / sub / f"{month}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            if f"{sub}/{month}" != drop:
                path.write_bytes(b"")
    (om_dir / "manifest_1996_2007.json").write_text("{}")


def frozen_om_dir(run, tmp_path, passes=True):
    om_dir = tmp_path / "om"
    (om_dir / "meta").mkdir(parents=True)
    (om_dir / "universe.parquet").write_bytes(b"u")
    (om_dir / "meta" / "secnmd.parquet").write_bytes(b"n")
    freeze = {"bridge": {"om_std": {"gate_passes": passes}}, "inputs": run.input_hashes(om_dir), "versions": run.versions()}
    run.FREEZE.write_text(json.dumps(freeze))
    return om_dir


def test_the_run_refuses_a_failed_bridge_and_changed_inputs(run, tmp_path):
    om_dir = frozen_om_dir(run, tmp_path, passes=False)
    blind_folder(om_dir)
    with pytest.raises(SystemExit, match="bridge"):
        run.check_before_run(om_dir)
    om_dir = frozen_om_dir(run, tmp_path / "again")
    blind_folder(om_dir)
    (om_dir / "universe.parquet").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="universe.parquet"):
        run.check_before_run(om_dir)


def test_the_run_refuses_an_incomplete_blind_pull_before_it_starts(run, tmp_path):
    om_dir = frozen_om_dir(run, tmp_path)
    blind_folder(om_dir, drop="stdopd/1999-02")
    with pytest.raises(SystemExit, match="stdopd/1999-02"):
        run.check_before_run(om_dir)
    (om_dir / "presample" / "stdopd" / "1999-02.parquet").write_bytes(b"")
    (om_dir / "manifest_1996_2007.json").unlink()
    with pytest.raises(SystemExit, match="manifest"):
        run.check_before_run(om_dir)
    (om_dir / "manifest_1996_2007.json").write_text("{}")
    run.check_before_run(om_dir)
    assert not run.ledger.read(run.LEDGER)


def test_a_start_marker_beside_the_data_stops_a_second_start_from_any_checkout(run, tmp_path):
    om_dir = frozen_om_dir(run, tmp_path)
    blind_folder(om_dir)
    (om_dir / run.MARKER).write_text("started elsewhere")
    with pytest.raises(SystemExit, match="already been started"):
        run.check_before_run(om_dir)


def test_the_verdicts_are_recorded_before_the_reported_steps_and_a_failure_after_them(run, tmp_path, monkeypatch):
    seen = {}

    def evaluate(folder, first, last, first_start, om_dir, on_scored):
        seen["started"] = any(e["name"] == run.STARTED for e in run.ledger.read(run.LEDGER))
        on_scored({"G1": {"gain": 0.1, "se": 0.01, "p": 0.001, "p_holm": 0.002, "folds": 38, "folds_better": 30, "outcome": "CONFIRMED"}},
                  pd.DataFrame({"fold": [-1], "date": [pd.Timestamp("2007-12-31")]}))
        raise RuntimeError("frozen code failed")

    monkeypatch.setattr(run, "check_before_run", lambda om_dir: {"frozen_at": "x"})
    monkeypatch.setattr(run, "evaluate", evaluate)
    with pytest.raises(RuntimeError):
        run.blind_run(tmp_path)
    entries = run.ledger.read(run.LEDGER)
    assert seen["started"] and [e["name"] for e in entries] == [run.STARTED, run.CLAIMS_SCORED, run.FAILED]
    assert entries[1]["verdict"] == "G1 CONFIRMED" and (tmp_path / run.MARKER).exists() and not run.RESULT.exists()
    assert len(pd.read_parquet(run.PREDICTIONS)) == 1                     # the forecasts are kept before the reported steps


def test_a_start_that_cannot_be_written_to_the_ledger_leaves_no_marker(run, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "check_before_run", lambda om_dir: {"frozen_at": "x"})
    run.LEDGER.write_text("not json")
    with pytest.raises(ValueError):
        run.blind_run(tmp_path)
    assert not (tmp_path / run.MARKER).exists()


def test_the_bridge_records_the_configs_and_the_fetch_script_with_its_code(run):
    recorded = run.recorded_code()
    assert set(run.FROZEN_FILES) <= set(recorded) and "scripts/bridge_optionmetrics.py" in recorded


def test_a_reported_step_that_fails_leaves_its_error_and_nothing_else(run):
    assert run.safely(lambda: {"a": 1}) == {"a": 1}
    assert run.safely(lambda: [][0]) == {"error": "IndexError: list index out of range"}


def write_with_code(path, extra, code):
    path.write_text(json.dumps({**extra, "code": code}))


def test_freeze_needs_a_passing_bridge_and_a_rehearsal_of_the_code_as_it_is(run, tmp_path):
    om_dir = tmp_path / "om"
    om_dir.mkdir()
    name = "scripts/presample_run.py"
    now = {name: run.sha256(run.ROOT / name)}
    write_with_code(run.REHEARSAL, {}, now)
    write_with_code(run.BRIDGE, {"om_std": {"gate_passes": True}}, {name: "0" * 64})
    with pytest.raises(SystemExit, match="bridge.*other code"):
        run.check_before_freeze(om_dir, None)
    write_with_code(run.BRIDGE, {"om_std": {"gate_passes": True}}, now)
    write_with_code(run.REHEARSAL, {}, {name: "0" * 64})
    with pytest.raises(SystemExit, match="rehearsal.*other code"):
        run.check_before_freeze(om_dir, None)
    write_with_code(run.REHEARSAL, {}, now)
    run.check_before_freeze(om_dir, None)
    write_with_code(run.BRIDGE, {"om_std": {"gate_passes": False}}, now)
    with pytest.raises(SystemExit, match="bridge fails"):
        run.check_before_freeze(om_dir, None)


def test_freezing_again_after_the_blind_pull_needs_a_recorded_reason(run, tmp_path):
    om_dir = tmp_path / "om"
    (om_dir / "presample").mkdir(parents=True)
    name = "scripts/presample_run.py"
    now = {name: run.sha256(run.ROOT / name)}
    write_with_code(run.REHEARSAL, {}, now)
    write_with_code(run.BRIDGE, {"om_std": {"gate_passes": True}}, now)
    with pytest.raises(SystemExit, match="--fix-note"):
        run.check_before_freeze(om_dir, None)
    run.check_before_freeze(om_dir, "the start failed before any blind file was opened: wrong folder")
