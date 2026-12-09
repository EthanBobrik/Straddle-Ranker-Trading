"""The date rules of scripts/fetch_optionmetrics.py: nothing after the development window, no blind-sample values before registration."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_optionmetrics.py"


@pytest.fixture
def fom(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fetch_optionmetrics", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REGISTRATION", tmp_path / "preregistration_presample.json")
    monkeypatch.setattr(module, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(module, "FREEZE", tmp_path / "presample_freeze.json")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    return module


def register(fom, text="{}", digest=None):
    fom.REGISTRATION.write_text(text)
    digest = digest or hashlib.sha256(text.encode()).hexdigest()
    fom.LEDGER.write_text(json.dumps([{"name": "preregistration_presample", "numbers": {"sha256": digest}}]))


def freeze(fom, files=("run.py",), content=None):
    hashes = {}
    for name in files:
        (fom.ROOT / name).write_text(content or f"code of {name}")
        hashes[name] = hashlib.sha256((fom.ROOT / name).read_bytes()).hexdigest()
    text = json.dumps({"hashes": hashes})
    fom.FREEZE.write_text(text)
    entries = json.loads(fom.LEDGER.read_text()) if fom.LEDGER.exists() else []
    entries.append({"name": "presample_freeze", "numbers": {"sha256": hashlib.sha256(text.encode()).hexdigest()}})
    fom.LEDGER.write_text(json.dumps(entries))


class FakeDB:
    def __init__(self):
        self.calls = []

    def raw_sql(self, sql, params=None, date_cols=None):
        self.calls.append((sql, params))
        return "rows"


def test_refuses_any_day_after_the_development_window(fom):
    register(fom)
    with pytest.raises(ValueError, match="nothing after 2025-04-22"):
        fom.check_window("2025-04-01", "2025-04-23")
    with pytest.raises(ValueError, match="nothing after"):
        fom.check_window("2025-04-01", "2025-04-23", counts_only=True)
    fom.check_window("2025-04-01", "2025-04-22")


def test_blind_sample_needs_the_registration_and_the_freeze(fom):
    with pytest.raises(ValueError, match="blind sample"):
        fom.check_window("2007-12-31", "2008-01-05")
    fom.check_window("2008-01-01", "2008-12-31")             # seen years need nothing
    fom.check_window("1996-01-01", "2007-12-31", counts_only=True)
    register(fom)
    with pytest.raises(ValueError, match="blind sample"):     # registered, but the run code is not frozen yet
        fom.check_window("1996-01-01", "2007-12-31")
    freeze(fom)
    fom.check_window("1996-01-01", "2007-12-31")


def test_a_changed_frozen_file_closes_the_blind_sample_again(fom):
    register(fom)
    freeze(fom)
    (fom.ROOT / "run.py").write_text("edited after the freeze")
    with pytest.raises(ValueError, match="blind sample"):
        fom.check_window("2000-01-01", "2000-12-31")


def test_a_rewritten_freeze_file_does_not_count(fom):
    register(fom)
    freeze(fom)
    (fom.ROOT / "run.py").write_text("edited after the freeze")
    new = {"hashes": {"run.py": hashlib.sha256(b"edited after the freeze").hexdigest()}}
    fom.FREEZE.write_text(json.dumps(new))                    # the hashes now match, but the ledger holds the old freeze
    with pytest.raises(ValueError, match="blind sample"):
        fom.check_window("2000-01-01", "2000-12-31")


def test_a_changed_registration_does_not_count(fom):
    register(fom, text='{"claims": 2}', digest="0" * 64)
    freeze(fom)
    with pytest.raises(ValueError, match="blind sample"):
        fom.check_window("2000-01-01", "2000-12-31")


def test_query_needs_bounds_and_passes_them(fom):
    db = FakeDB()
    with pytest.raises(ValueError, match="bounds its dates"):
        fom.query(db, "SELECT * FROM optionm.secprd2010", "2010-01-01", "2010-12-31")
    with pytest.raises(ValueError, match="nothing after"):
        fom.query(db, "SELECT 1 WHERE date BETWEEN %(first)s AND %(last)s", "2025-01-01", "2025-12-31")
    assert db.calls == []
    fom.query(db, "SELECT 1 WHERE date BETWEEN %(first)s AND %(last)s", "2010-01-01", "2010-12-31", s=[1])
    sql, params = db.calls[0]
    assert str(params["first"]) == "2010-01-01" and str(params["last"]) == "2010-12-31" and params["s"] == [1]


class FrameDB(FakeDB):
    """Answers every query with a small table: one current name, or one row of anything else."""

    def raw_sql(self, sql, params=None, date_cols=None):
        import pandas as pd
        self.calls.append((sql, params))
        if "optionm.secnmd" in sql and "ticker = ANY" in sql:
            return pd.DataFrame({"secid": [1.0], "effect_date": ["2020-01-01"], "ticker": ["SPY"], "issuer": ["x"], "issue": ["x"], "class": [None]})
        if "ROW_NUMBER()" in sql:                           # the universe query: the same table universe_file writes
            years = list(range(1996, 2026))
            return pd.DataFrame({"secid": [2.0] * len(years), "year": years, "volume": [1.0] * len(years), "rank": [1] * len(years)})
        return pd.DataFrame({"secid": [1.0], "date": [(params or {}).get("first")]})


def universe_file(fom, tmp_path):
    import pandas as pd
    years = range(1996, 2026)
    pd.DataFrame({"secid": [2] * len(years), "year": list(years), "volume": [1.0] * len(years), "rank": [1] * len(years)}).to_parquet(
        tmp_path / "universe.parquet", index=False)


def test_fetch_asks_for_nothing_after_the_window_and_writes_every_month(fom, tmp_path):
    universe_file(fom, tmp_path)
    db = FrameDB()
    fom.fetch(db, tmp_path, 2025, 2025)
    lasts = [str(p["last"]) for _, p in db.calls if p and "last" in p]
    assert max(lasts) == "2025-04-22"
    chain_firsts = [str(p["first"]) for sql, p in db.calls if p and "opprcd" in sql]
    assert min(chain_firsts) == "2025-01-01"                                 # chains only in the years asked for
    assert sorted(f.name for f in (tmp_path / "chain_near").iterdir()) == ["2025-01.parquet", "2025-02.parquet", "2025-03.parquet", "2025-04.parquet"]
    (tmp_path / "chain_near" / "._2025-01.parquet").write_bytes(b"\x00\x05\x16\x07 macOS AppleDouble")
    before = len(db.calls)
    fom.fetch(db, tmp_path, 2025, 2025)                                      # a second run pulls nothing again, and skips ._ files
    assert all("opprcd" not in sql and "secprd" not in sql for sql, _ in db.calls[before:])


def test_fetch_of_the_blind_sample_stops_before_its_first_value(fom, tmp_path):
    universe_file(fom, tmp_path)
    db = FrameDB()
    with pytest.raises(ValueError, match="blind sample"):
        fom.fetch(db, tmp_path, 1996, 2007)
    assert not any(("secprd" in sql or "opprcd" in sql or "stdopd" in sql) for sql, _ in db.calls)


def test_current_name_is_the_security_that_carried_the_ticker_last(fom):
    import pandas as pd
    names = pd.DataFrame({"secid": [101822.0, 125977.0, 139322.0, 139322.0, 999.0],
                          "effect_date": ["2000-09-27", "2006-03-17", "2009-08-06", "2018-04-05", "2025-06-01"],
                          "ticker": ["AVGO", "AVGO", "AVGO", "AVGO", "AVGO"]})
    out = fom.pick_current(names)                     # 999 took the ticker after the development window: not seen
    assert out["secid"].tolist() == [139322]


def test_volume_is_the_only_value_read_from_the_blind_years_before_the_freeze(fom, tmp_path):
    universe_file(fom, tmp_path)
    db = FrameDB()
    fom.fetch(db, tmp_path, 2025, 2025)
    for sql, params in db.calls:
        if params and "first" in params and str(params["first"]) < "2008":
            assert "opvold" in sql and "SELECT secid, date, cp_flag, volume FROM" in sql, sql


def test_names_are_asked_for_only_to_the_end_of_the_window(fom, tmp_path):
    universe_file(fom, tmp_path)
    db = FrameDB()
    fom.fetch(db, tmp_path, 2025, 2025)
    secnmd = [sql for sql, _ in db.calls if "optionm.secnmd" in sql]
    assert secnmd and all("effect_date <= '2025-04-22'" in sql for sql in secnmd)


def test_a_later_freeze_entry_replaces_the_first(fom):
    register(fom)
    freeze(fom)                                     # the first freeze
    freeze(fom, content="fixed before any blind file was opened")   # appends a second presample_freeze entry
    fom.check_window("2000-01-01", "2000-12-31")


def test_the_blind_pull_refuses_a_universe_file_that_the_query_would_not_give(fom, tmp_path, monkeypatch):
    import pandas as pd
    universe_file(fom, tmp_path)
    register(fom)
    freeze(fom)
    other = pd.read_parquet(tmp_path / "universe.parquet").assign(secid=3)
    monkeypatch.setattr(fom, "universe", lambda db: other)
    with pytest.raises(ValueError, match="universe"):
        fom.fetch(FrameDB(), tmp_path, 1996, 2007)
