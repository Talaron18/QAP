"""Probe (and optionally extract) Compustat Global for the Chinese AI names: Zhipu, SenseTime, MiniMax, iFlytek.

    WRDS_USERNAME=you python scripts/probe_global.py [--words ZHIPU SENSETIME ...] [--extract]

Settles three questions before any data is relied on (nothing in the repo records Compustat Global access: the probes so far covered
comp_na_daily_all, cboe, the JKP tables and the option schemas):
1. PERMISSION: has_schema_privilege / has_table_privilege and a real `select ... limit 1` on comp_global_daily.{g_funda,g_secd,g_company,g_names}.
2. FIELDS: which of the requested columns exist in g_funda (revt cogs ni act lct invt rect at lt ceq oancf) and g_secd (prccd prchd prcld cshtrd cshoc).
3. COVERAGE: company-name search in g_company, then per matched gvkey the g_funda years (fyear 2021-2025) with the non-null count of each field,
   and the g_secd securities (tic, exchg, currency, first/last datadate; Zhipu is HKEX 02513, so tic 2513 / 02513 is also tried).
Prints and writes data/global_probe.txt (git-ignored; paste it back). With --extract it also writes data/raw/global_funda.parquet (every
g_funda row of the matched gvkeys, fyear 2021-2025, ALL format flavours kept: dedupe on indfmt/datafmt/consol/popsrc afterwards) and
data/raw/global_secd.parquet (g_secd rows of the matched securities, datadate <= today; for the daily file see --since). Every statement has a
90 s timeout and its own try/except.
"""
import argparse
import datetime as dt
import importlib.util
import pathlib
import re
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIB = "comp_global_daily"
FUNDA, SECD, COMPANY, NAMES = (f"{LIB}.{t}" for t in ("g_funda", "g_secd", "g_company", "g_names"))
FUNDA_FIELDS = ["revt", "cogs", "ni", "act", "lct", "invt", "rect", "at", "lt", "ceq", "oancf"]
# g_funda has no `ni` (probe 2026-11-28): any of these that exist are pulled as net-income stand-ins and listed in the probe
NI_CANDIDATES = ["ib", "ibc", "ibcom", "nicon", "niadj", "pi", "xi", "ni"]
SECURITY = f"{LIB}.g_security"
SECD_FIELDS = ["prccd", "prchd", "prcld", "cshtrd", "cshoc"]
FUNDA_KEYS = ["gvkey", "datadate", "fyear", "indfmt", "datafmt", "consol", "popsrc", "curcd"]
SECD_KEYS = ["gvkey", "iid", "datadate", "curcdd", "fic"]
DEFAULT_WORDS = ["ZHIPU", "KNOWLEDGE ATLAS", "Z.AI", "SENSETIME", "MINIMAX", "IFLYTEK", "IFLY TEK"]
DEFAULT_GVKEYS = ["370385"]  # Z AI CO LTD (Zhipu, HKEX 02513): its g_company name is "Z AI", which no name search on ZHIPU / Z.AI matched
DEFAULT_TICS = ["2513", "02513", "20", "0020", "100", "0100", "002230"]
FY_FROM, FY_TO = 2021, 2025
SAFE = re.compile(r"^[A-Za-z0-9.\-^ ]{1,40}$")


def _probe_secd():
    spec = importlib.util.spec_from_file_location("probe_secd", ROOT / "scripts" / "probe_secd.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = _probe_secd()
try_sql, fmt_frame = P.try_sql, P.fmt_frame


def check_safe(items: list[str], what: str) -> list[str]:
    bad = [x for x in items if not SAFE.match(x)]
    if bad:
        raise SystemExit(f"{what}: unexpected characters in {bad}")
    return items


def catalogue_sql() -> str:
    names = ", ".join(f"'{t}'" for t in ("g_funda", "g_secd", "g_company", "g_names", "g_security", "g_exrt_dly"))
    return (f"select n.nspname as lib, c.relname as tbl, c.relkind as kind, cast(c.reltuples as bigint) as approx_rows, "
            f"has_schema_privilege(n.oid, 'USAGE') as usage_ok, has_table_privilege(c.oid, 'SELECT') as select_ok "
            f"from pg_class c join pg_namespace n on n.oid = c.relnamespace "
            f"where n.nspname like 'comp_global%%' and c.relname in ({names}) order by 1, 2")


def company_sql(words: list[str]) -> str:
    cond = " or ".join(f"conm ilike '%%{w}%%'" for w in check_safe(words, "words"))
    return f"select * from {COMPANY} where {cond} order by conm"


def security_sql(gvkeys: list[str], tics: list[str], cols: list[str]) -> str:
    """g_security carries tic / isin / exchg; g_secd has no tic column."""
    keys = [c for c in ("gvkey", "iid", "tic", "isin", "sedol", "exchg", "excntry", "secstat", "tpci", "dlrsni") if c in cols]
    gv = ", ".join(f"'{g}'" for g in check_safe(gvkeys, "gvkeys")) or "''"
    tl = ", ".join(f"'{t}'" for t in check_safe(tics, "tics"))
    cond = f"gvkey in ({gv}) or tic in ({tl})" if "tic" in cols else f"gvkey in ({gv})"
    return f"select {', '.join(keys)} from {SECURITY} where {cond} order by gvkey, iid"


def secd_ids_sql(pairs: list[tuple[str, str]], cols: list[str], start: str = "2018-01-01") -> str:
    keys = [c for c in SECD_KEYS if c in cols and c != "datadate"]
    check_safe([x for p in pairs for x in p], "gvkey/iid")
    cond = " or ".join(f"(gvkey = '{g}' and iid = '{i}')" for g, i in pairs) or "false"
    return (f"select {', '.join(keys)}, count(*) as n, min(datadate) as first_date, max(datadate) as last_date from {SECD} "
            f"where datadate >= '{start}' and datadate <= current_date and ({cond}) group by {', '.join(keys)} order by gvkey, iid")


def funda_sql(gvkeys: list[str], cols: list[str], fy_from: int = FY_FROM, fy_to: int = FY_TO) -> str:
    sel = [f'"{c}"' for c in dict.fromkeys(FUNDA_KEYS + FUNDA_FIELDS + NI_CANDIDATES) if c in cols]  # "at" is a keyword in some SQL dialects: quote every name
    gv = ", ".join(f"'{g}'" for g in check_safe(gvkeys, "gvkeys"))
    return (f"select {', '.join(sel)} from {FUNDA} where gvkey in ({gv}) and fyear between {int(fy_from)} and {int(fy_to)} "
            f"order by gvkey, fyear, datadate")


def secd_rows_sql(pairs: list[tuple[str, str]], cols: list[str], since: str) -> str:
    sel = [c for c in SECD_KEYS + SECD_FIELDS + ["ajexdi", "trfd"] if c in cols]
    cond = " or ".join(f"(gvkey = '{g}' and iid = '{i}')" for g, i in pairs)
    check_safe([x for p in pairs for x in p], "gvkey/iid")
    return (f"select {', '.join(sel)} from {SECD} where ({cond}) and datadate >= '{since}' and datadate <= current_date "
            f"order by gvkey, iid, datadate")


def columns(db, table: str, log) -> list[str] | None:
    lib, tbl = table.split(".")
    r = try_sql(db, f"select column_name, data_type from information_schema.columns where table_schema = '{lib}' "
                    f"and table_name = '{tbl}' order by ordinal_position")
    if isinstance(r, str):
        log(f"  columns of {table}: {r}")
        return None
    cols = [str(x) for x in r["column_name"]]
    log(f"  {table}: {len(cols)} columns" if cols else f"  {table}: no columns visible")
    return cols or None


def field_check(cols: list[str] | None, wanted: list[str], table: str, log) -> None:
    if cols is None:
        log(f"  fields in {table}: columns unknown")
        return
    have = [f for f in wanted if f in cols]
    miss = [f for f in wanted if f not in cols]
    log(f"  {table} requested fields present: {' '.join(have) or 'none'}" + (f"   MISSING: {' '.join(miss)}" if miss else "   (all present)"))


def main(argv=None, db=None, out="data/global_probe.txt", raw="data/raw") -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--words", nargs="*", default=DEFAULT_WORDS, help="company-name words (ILIKE)")
    ap.add_argument("--gvkeys", nargs="*", default=DEFAULT_GVKEYS, help="gvkeys added to the matched companies")
    ap.add_argument("--tics", nargs="*", default=DEFAULT_TICS, help="exchange tickers tried in g_secd (HK tickers are numeric)")
    ap.add_argument("--extract", action="store_true", help="also write the g_funda / g_secd rows of the matched companies to data/raw")
    ap.add_argument("--ipo-from", default="2025-12-15", help="IPO window start for the unknown-name search (Zhipu listed in January 2026)")
    ap.add_argument("--ipo-to", default="2026-02-15")
    ap.add_argument("--since", default="2024-01-01", help="first datadate of the --extract g_secd file")
    a = ap.parse_args(argv)
    if db is None:
        from qap.wrds_client import connect
        db = connect()
    lines: list[str] = []

    def log(m=""):
        print(m, flush=True)
        lines.append(str(m))

    try_sql(db, "set statement_timeout = 90000")
    log(f"# Compustat Global probe {dt.date.today()}   words: {' | '.join(a.words)}   tics: {' '.join(a.tics)}")

    log("\n## 1. PERMISSION (catalogue, then a real select limit 1)")
    cat = try_sql(db, catalogue_sql())
    log("  " + cat if isinstance(cat, str) else ("\n".join(fmt_frame(cat)) if len(cat) else "  no comp_global* relation visible in pg_class"))
    ok = {}
    for t in (FUNDA, SECD, COMPANY, NAMES):
        r = try_sql(db, f"select * from {t} limit 1")
        ok[t] = not isinstance(r, str)
        log(f"  select {t}: " + ("OK" if ok[t] else r))

    log("\n## 2. FIELDS")
    fcols = columns(db, FUNDA, log) if ok[FUNDA] else None
    scols = columns(db, SECD, log) if ok[SECD] else None
    field_check(fcols, FUNDA_FIELDS, FUNDA, log)
    if fcols is not None and "ni" not in fcols:
        log("  net-income stand-ins present in g_funda: " + (" ".join(c for c in NI_CANDIDATES if c in fcols) or "none"))
        log("  other income-like columns: " + " ".join(c for c in fcols if re.match(r"^(ni|ib|pi|xi|ebit|oi)", c))[:400])
    if scols is not None:
        log("  g_secd columns: " + " ".join(scols))
    field_check(scols, SECD_FIELDS, SECD, log)

    gvkeys: list[str] = []
    if ok[COMPANY]:
        log(f"\n## 3. COMPANY SEARCH in {COMPANY}")
        co = try_sql(db, company_sql(a.words))
        if isinstance(co, str):
            log("  " + co)
        elif not len(co):
            log("  no company name matches (a recent IPO may be missing or carried under another name: try --words with the Chinese name or a prospectus spelling)")
        else:
            show = [c for c in ("gvkey", "conm", "conml", "loc", "fic", "ipodate", "dldte", "costat", "sic", "gsector") if c in co.columns]
            log("\n".join(fmt_frame(co[show])))
            gvkeys = sorted({str(g) for g in co["gvkey"]})
    else:
        log("\n## 3. COMPANY SEARCH skipped: g_company not readable")

    if a.gvkeys:
        gvkeys = sorted(set(gvkeys) | set(check_safe(a.gvkeys, "gvkeys")))
        if ok[COMPANY]:
            log(f"\n## 3a. gvkeys added by --gvkeys: {' '.join(a.gvkeys)}")
            ex = try_sql(db, f"select gvkey, conm, conml, loc, fic, ipodate, costat from {COMPANY} where gvkey in ({', '.join(repr(g) for g in a.gvkeys)})")
            log("  " + ex if isinstance(ex, str) else ("\n".join(fmt_frame(ex)) if len(ex) else "  not in g_company"))
    if ok[COMPANY]:
        log(f"\n## 3b. IPOs in {COMPANY} between {a.ipo_from} and {a.ipo_to} (China / Hong Kong): finds a company whose name is not known")
        check_safe([a.ipo_from, a.ipo_to], "ipo window")
        ipo = try_sql(db, f"select gvkey, conm, conml, loc, fic, ipodate, costat from {COMPANY} where ipodate between '{a.ipo_from}' "
                          f"and '{a.ipo_to}' and (loc in ('CHN', 'HKG') or fic in ('CHN', 'HKG')) order by ipodate, conm")
        log("  " + ipo if isinstance(ipo, str) else ("\n".join(fmt_frame(ipo)) if len(ipo) else "  none"))
    if ok[NAMES]:
        log(f"\n## 3c. {NAMES} (former names): {' '.join(a.words)}")
        nm = try_sql(db, "select * from " + NAMES + " where " + " or ".join(f"conm ilike '%%{w}%%'" for w in check_safe(a.words, "words")) + " limit 40")
        log("  " + nm if isinstance(nm, str) else ("\n".join(fmt_frame(nm)) if len(nm) else "  none"))
    if ok[SECD]:
        log(f"\n## 3d. {SECD} securities named like the words, datadate >= 2025-12-01 (g_secd has conm)")
        sn = try_sql(db, "select gvkey, iid, conm, exchg, curcdd, min(datadate) as first_date, max(datadate) as last_date from " + SECD +
                         " where datadate >= '2025-12-01' and datadate <= current_date and (" +
                         " or ".join(f"conm ilike '%%{w}%%'" for w in a.words) + ") group by gvkey, iid, conm, exchg, curcdd order by conm, iid")
        log("  " + sn if isinstance(sn, str) else ("\n".join(fmt_frame(sn)) if len(sn) else "  none"))

    pairs: list[tuple[str, str]] = []
    log(f"\n## 4. SECURITIES: {SECURITY} (matched gvkeys, or tickers {' '.join(a.tics)}), then {SECD} date ranges")
    sc = columns(db, SECURITY, log)
    sec = try_sql(db, security_sql(gvkeys, a.tics, sc or ["gvkey", "iid"]))
    if isinstance(sec, str):
        log("  " + sec)
    elif not len(sec):
        log("  nothing found")
    else:
        log("\n".join(fmt_frame(sec)))
        log("  note: a short numeric ticker such as 20 or 100 can belong to an unrelated security; keep only rows whose gvkey matches a company above")
        extra = sorted({str(g) for g in sec["gvkey"]} - set(gvkeys))
        if extra:
            co2 = try_sql(db, f"select gvkey, conm, loc, fic, ipodate from {COMPANY} where gvkey in ({', '.join(repr(g) for g in check_safe(extra, 'gvkeys'))})")
            log("  gvkeys found only by ticker (names):")
            log("  " + co2 if isinstance(co2, str) else "\n".join(fmt_frame(co2)))
        pairs = sorted({(str(r.gvkey), str(r.iid)) for r in sec.itertuples()})
    if ok[SECD] and scols and pairs:
        sr = try_sql(db, secd_ids_sql(pairs, scols))
        log("  " + sr if isinstance(sr, str) else "\n".join(fmt_frame(sr)))

    fund = None
    if ok[FUNDA] and fcols and gvkeys:
        log(f"\n## 5. g_funda rows of the matched gvkeys, fyear {FY_FROM}-{FY_TO}")
        fund = try_sql(db, funda_sql(gvkeys, fcols))
        if isinstance(fund, str):
            log("  " + fund)
            fund = None
        elif not len(fund):
            log("  no rows")
            fund = None
        else:
            log("\n".join(fmt_frame(fund)))
            nn = fund.groupby("gvkey")[[f for f in dict.fromkeys(FUNDA_FIELDS + NI_CANDIDATES) if f in fund.columns]].count()
            log("  non-null count per gvkey and field (all format flavours pooled):")
            log("\n".join(fmt_frame(nn.reset_index())))

    if a.extract:
        raw_dir = pathlib.Path(raw)
        raw_dir.mkdir(parents=True, exist_ok=True)
        if fund is not None:
            fund.to_parquet(raw_dir / "global_funda.parquet", index=False)
            log(f"\nwrote {raw_dir / 'global_funda.parquet'} ({len(fund)} rows)")
        if pairs and scols:
            sd = try_sql(db, secd_rows_sql(pairs, scols, a.since))
            if isinstance(sd, str):
                log("\nsecd extract failed: " + sd)
            else:
                sd.to_parquet(raw_dir / "global_secd.parquet", index=False)
                log(f"\nwrote {raw_dir / 'global_secd.parquet'} ({len(sd)} rows, {len(pairs)} securities incl. any tic-only matches: filter by gvkey)")
    p = pathlib.Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
