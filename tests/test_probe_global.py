"""Compustat Global probe: SQL builders, input validation and a full run against DuckDB stub tables (SYNTHETIC rows)."""
import importlib.util
import pathlib

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")
ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe_global", ROOT / "scripts" / "probe_global.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


class FakeDb:
    def __init__(self):
        self.con = duckdb.connect()
        self.con.execute("create schema comp_global_daily")
        self.con.execute("create table comp_global_daily.g_company (gvkey varchar, conm varchar, loc varchar, fic varchar, ipodate date)")
        self.con.execute("insert into comp_global_daily.g_company values ('900001', 'ZHIPU AI SYNTH', 'HKG', 'CHN', '2026-01-08'), "
                         "('900002', 'OTHER CO', 'USA', 'USA', null)")
        self.con.execute("create table comp_global_daily.g_names (gvkey varchar)")
        self.con.execute("create table comp_global_daily.g_funda (gvkey varchar, datadate date, fyear int, indfmt varchar, datafmt varchar, "
                         "consol varchar, popsrc varchar, curcd varchar, revt double, cogs double, act double, lct double, "
                         "invt double, rect double, \"at\" double, lt double, ceq double, ib double)")
        self.con.execute("insert into comp_global_daily.g_funda values ('900001', '2024-12-31', 2024, 'INDL', 'HIST_STD', 'C', 'I', 'CNY', "
                         "10, 4, 9, 5, 1, 2, 20, 12, 8, -3.5), ('900001', '2025-12-31', 2025, 'INDL', 'HIST_STD', 'C', 'I', 'CNY', "
                         "12, 5, 9, 6, 1, 2, 22, 14, 8, -4.5)")
        self.con.execute("create table comp_global_daily.g_secd (gvkey varchar, iid varchar, datadate date, "
                         "curcdd varchar, fic varchar, prccd double, prchd double, prcld double, cshtrd double, cshoc double, "
                         "ajexdi double, trfd double)")
        self.con.execute("insert into comp_global_daily.g_secd values ('900001', '01W', '2026-01-09', 'HKD', 'CHN', "
                         "100, 105, 98, 1e6, 4e8, 1, 1), ('900003', '01W', '2026-01-09', 'HKD', 'CHN', 50, 51, 49, 1e5, 1e8, 1, 1)")
        self.con.execute("create table comp_global_daily.g_security (gvkey varchar, iid varchar, tic varchar, isin varchar, exchg int)")
        self.con.execute("insert into comp_global_daily.g_security values ('900001', '01W', '2513', 'XX', 171), ('900003', '01W', '2513', 'YY', 171)")

    def raw_sql(self, sql, date_cols=None):
        return self.con.execute(sql).fetchdf()


def test_sql_builders_reject_unsafe_input():
    with pytest.raises(SystemExit):
        G.company_sql(["x'; drop table y; --"])
    with pytest.raises(SystemExit):
        G.funda_sql(["1' or '1'='1"], ["gvkey", "fyear"])


def test_funda_sql_selects_only_existing_columns():
    s = G.funda_sql(["900001"], ["gvkey", "fyear", "revt", "nope"])
    assert '"revt"' in s and "nope" not in s and "fyear between 2021 and 2025" in s


def test_full_run_and_extract(tmp_path):
    out = tmp_path / "probe.txt"
    rc = G.main(["--extract"], db=FakeDb(), out=str(out), raw=str(tmp_path / "raw"))
    assert rc == 0
    txt = out.read_text()
    assert "ZHIPU AI SYNTH" in txt and "requested fields present" in txt and "MISSING: ni oancf" in txt
    assert "net-income stand-ins present in g_funda: ib" in txt and "gvkeys found only by ticker" in txt
    f = pd.read_parquet(tmp_path / "raw" / "global_funda.parquet")
    assert list(f["fyear"]) == [2024, 2025] and list(f["ib"]) == [-3.5, -4.5]
    s = pd.read_parquet(tmp_path / "raw" / "global_secd.parquet")
    assert set(s["gvkey"]) == {"900001", "900003"}
