"""I/B/E/S probe: input validation, condition builder and a full run against DuckDB stub tables (SYNTHETIC rows)."""
import importlib.util
import pathlib

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")
ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe_ibes", ROOT / "scripts" / "probe_ibes.py")
I = importlib.util.module_from_spec(spec)
spec.loader.exec_module(I)


class FakeDb:
    def __init__(self):
        c = self.con = duckdb.connect()
        c.execute("create schema ibes")
        c.execute("create schema comp_global_daily")
        c.execute("create table comp_global_daily.g_security (gvkey varchar, iid varchar, sedol varchar, isin varchar, exchg int)")
        c.execute("insert into comp_global_daily.g_security values ('370385', '01W', 'SEDOLZ1', 'ISINZ1', 170)")
        c.execute("create table ibes.ptgdet (ticker varchar, cusip varchar, cname varchar, oftic varchar, estimid varchar, analyst varchar, "
                  "value double, horizon int, estcur varchar, anndats date)")
        c.execute("insert into ibes.ptgdet values ('ZAI1', null, 'Z AI CO LTD', '2513', 'BROKA', 'LI', 300, 12, 'HKD', '2026-01-20'), "
                  "('ZAI1', null, 'Z AI CO LTD', '2513', 'BROKB', 'WANG', 280, 12, 'HKD', '2026-02-03'), "
                  "('ZAI1', null, 'Z AI CO LTD', '2513', 'BROKA', 'LI', 250, 12, 'HKD', '2025-12-01'), "
                  "('OTH', null, 'Z AIRLINES SYNTH', 'OTH', 'BROKC', 'X', 1, 12, 'USD', '2026-01-20'), "
                  "('XXX', null, 'UNRELATED', 'XXX', 'BROKC', 'Y', 1, 12, 'USD', '2026-01-20')")
        c.execute("create table ibes.recddet (ticker varchar, cusip varchar, cname varchar, oftic varchar, estimid varchar, analyst varchar, "
                  "ireccd int, etext varchar, anndats date)")
        c.execute("insert into ibes.recddet values ('ZAI1', null, 'Z AI CO LTD', '2513', 'BROKA', 'LI', 2, 'BUY', '2026-01-20')")

    def raw_sql(self, sql, date_cols=None):
        return self.con.execute(sql).fetchdf()


def test_bad_input_refused():
    with pytest.raises(SystemExit):
        I.match_condition(["cname"], ["x'; drop table t; --"], [], {})
    with pytest.raises(SystemExit):
        I.rows_sql("ibes.ptgdet", ["ticker", "anndats"], ["a' or '1'='1"], "2026-01-01")


def test_short_names_match_as_prefix_only():
    cond = I.match_condition(["cname", "oftic", "ticker"], ["Z AI", "KNOWLEDGE ATLAS"], ["2513"], {"sedol": ["S1"]})
    assert "cname ilike 'Z AI %%'" in cond and "cname ilike '%%KNOWLEDGE ATLAS%%'" in cond
    assert "oftic in ('2513')" in cond and "sedol" not in cond      # no sedol column in this table


def test_full_run(tmp_path):
    out = tmp_path / "ibes.txt"
    assert I.main([], db=FakeDb(), out=str(out), raw=str(tmp_path / "raw")) == 0
    txt = out.read_text()
    assert "SEDOLZ1" in txt and "Z AI CO LTD" in txt
    p = pd.read_csv(tmp_path / "raw" / "ibes_ptgdet_zai.csv")
    # the 2025 row is before --from; 'Z AIRLINES' (leading word differs) and UNRELATED are not matched
    assert sorted(p["estimid"]) == ["BROKA", "BROKB"] and set(p["ticker"]) == {"ZAI1"}
    r = pd.read_csv(tmp_path / "raw" / "ibes_recddet_zai.csv")
    assert list(r["etext"]) == ["BUY"]


def test_access_only_runs_and_reports_readable_views(tmp_path):
    out = tmp_path / "acc.txt"
    assert I.main(["--access-only"], db=FakeDb(), out=str(out), raw=str(tmp_path / "raw")) == 0
    txt = out.read_text()
    assert "ACCESS MAP" in txt   # pg_catalog queries fail on DuckDB and are reported as errors, never raised
