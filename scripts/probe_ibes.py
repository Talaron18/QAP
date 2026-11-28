"""Probe and export I/B/E/S analyst price targets (ibes.ptgdet) and recommendations (ibes.recddet) for Z.AI / Knowledge Atlas (Zhipu, HKEX 02513).

    WRDS_USERNAME=you python scripts/probe_ibes.py [--names "Z AI" ZHIPU "KNOWLEDGE ATLAS"] [--tickers 2513 02513] [--sedols ...] [--from 2026-01-01]

I/B/E/S has its own identifiers (ticker, cusip / sedol / isin where the table carries them, oftic, cname), so the script first FINDS the company:
1. PERMISSION / TABLES: has_table_privilege and a real `select * limit 1` on ibes.ptgdet and ibes.recddet; every ibes relation whose name looks like
   price targets, recommendations, identifiers or brokers; the columns of both tables.
2. IDENTIFIERS: the SEDOL / ISIN of Zhipu from Compustat Global (gvkey 370385, comp_global_daily.g_security) as a cross-check key.
3. MATCH: rows of each table since 2025-10-01 whose cname matches --names (the whole name or a leading word for short names such as 'Z AI' (not 'Z AIRLINES')),
   whose oftic / ticker is in --tickers, or whose sedol / isin / cusip (when a column exists) is in the Global ids; the distinct (ticker, oftic, cname, ...) found.
4. EXPORT: every row of both tables for the matched I/B/E/S tickers with announce date >= --from (default 2026-01-01), written to data/raw/ibes_ptgdet_zai.csv and
   data/raw/ibes_recddet_zai.csv (all columns), and a compact broker table (date, broker, analyst, rating, target, currency) printed and saved in data/ibes_probe.txt.
Nothing is downloaded beyond those rows. Every statement has a 90 s timeout and its own try/except.
"""
import argparse
import datetime as dt
import importlib.util
import pathlib
import re
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PTG, REC = "ibes.ptgdet", "ibes.recddet"
GVKEY = "370385"
G_SECURITY = "comp_global_daily.g_security"
DEFAULT_NAMES = ["Z AI", "Z.AI", "ZHIPU", "KNOWLEDGE ATLAS"]
DEFAULT_TICKERS = ["2513", "02513", "2513.HK", "2513HK", "2513 HK"]
SAFE = re.compile(r"^[A-Za-z0-9.\-^ &]{1,40}$")
ID_COLS = ["ticker", "oftic", "cusip", "sedol", "isin", "cname"]
DATE_COLS = ["anndats", "anndats_conv", "actdats", "revdats", "anndate"]
# compact table: first existing column of each group
SHOW = [("anndats",), ("estimid", "brokerid", "analys"), ("analyst", "analys", "amaskcd"), ("ireccd", "irecd", "erecd", "rating"),
        ("etext",), ("value", "ptg", "target"), ("horizon",), ("estcur", "curr", "curcd")]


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


def q(c: str) -> str:
    return f'"{c}"'


def date_col(cols: list[str]) -> str | None:
    return next((c for c in DATE_COLS if c in cols), None)


def match_condition(cols: list[str], names: list[str], tickers: list[str], ids: dict[str, list[str]]) -> str:
    """OR of: cname prefix / contains the name (names are matched as a prefix, 'ZHIPU' / 'KNOWLEDGE ATLAS' also as a substring),
    oftic / ticker in tickers, sedol / isin / cusip in the Global ids. Empty string if no usable column."""
    parts = []
    if "cname" in cols:
        for n in check_safe(names, "names"):
            if len(n) <= 5:   # short names like 'Z AI': the whole name or a leading WORD (not 'Z AIRLINES')
                parts.append(f"(cname ilike '{n}' or cname ilike '{n} %%')")
            else:
                parts.append(f"cname ilike '%%{n}%%'")
    for c in ("oftic", "ticker"):
        if c in cols and tickers:
            parts.append(f"{c} in ({', '.join(repr(t) for t in check_safe(tickers, 'tickers'))})")
    for c in ("sedol", "isin", "cusip"):
        if c in cols and ids.get(c):
            parts.append(f"{c} in ({', '.join(repr(t) for t in check_safe(ids[c], c))})")
    return " or ".join(parts)


def identity_sql(table: str, cols: list[str], cond: str, since: str) -> str:
    keys = [c for c in ID_COLS if c in cols]
    dc = date_col(cols)
    where = f"({cond})" + (f" and {dc} >= '{since}'" if dc else "")
    return (f"select {', '.join(q(c) for c in keys)}, count(*) as n" + (f", min({dc}) as first_date, max({dc}) as last_date" if dc else "") +
            f" from {table} where {where} group by {', '.join(q(c) for c in keys)} order by {q(keys[0])}")


def rows_sql(table: str, cols: list[str], tickers: list[str], start: str) -> str:
    dc = date_col(cols)
    tl = ", ".join(repr(t) for t in check_safe(tickers, "ibes tickers"))
    return f"select * from {table} where ticker in ({tl})" + (f" and {dc} >= '{start}'" if dc else "") + (f" order by {dc}" if dc else "")


def compact(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for group in SHOW:
        c = next((g for g in group if g in df.columns and g not in out), None)
        if c:
            out[c] = df[c]
    return pd.DataFrame(out)


def columns(db, table: str, log) -> list[str] | None:
    lib, tbl = table.split(".")
    r = try_sql(db, f"select column_name from information_schema.columns where table_schema = '{lib}' and table_name = '{tbl}' order by ordinal_position")
    if isinstance(r, str):
        log(f"  columns of {table}: {r}")
        return None
    cols = [str(x) for x in r["column_name"]]
    log(f"  {table}: {len(cols)} columns: " + " ".join(cols))
    return cols or None


ANALYST_RE = r"ptg|target|recomm|recd|estimate|analyst|broker|consensus|ibes|ibs"
SCHEMA_RE = r"ibes|tr_|refinitiv|lseg|factset|fds|ciq|capiq|broker|analyst|estim|zacks|visible"


def access_map(db, log) -> None:
    """Settle in one run whether ANY analyst-target / recommendation data is readable, and where it lives."""
    log("\n## ACCESS MAP")
    sc = try_sql(db, "select n.nspname as schema, has_schema_privilege(n.oid, 'USAGE') as usage_ok from pg_namespace n "
                     f"where n.nspname ~* '{SCHEMA_RE}' order by 1")
    log("  schemas whose name looks like I/B/E/S, Refinitiv, FactSet, Capital IQ, estimates (usage_ok = may read):")
    log("  " + sc if isinstance(sc, str) else "\n".join(fmt_frame(sc, "    ")))
    views = try_sql(db, "select c.relname as view, cast(obj_description(c.oid) is not null as boolean) as has_comment from pg_class c "
                        "join pg_namespace n on n.oid = c.relnamespace where n.nspname = 'ibes' and c.relkind in ('v', 'r', 'm') order by 1")
    if isinstance(views, str):
        log("  ibes relations: " + views)
        return
    log(f"  ibes relations ({len(views)}): real `select * limit 1` on each:")
    ok, bad = [], {}
    for v in views["view"]:
        r = try_sql(db, f"select * from ibes.{v} limit 1")
        if isinstance(r, str):
            m = re.search(r"permission denied for schema (\w+)", r)
            bad.setdefault(m.group(1) if m else r[:80], []).append(v)
        else:
            ok.append(v)
    log("    readable: " + (" ".join(ok) or "none"))
    for why, vs in bad.items():
        log(f"    denied ({why}): {' '.join(vs)}")
    other = try_sql(db, "select n.nspname as schema, c.relname as relation, c.relkind as kind from pg_class c join pg_namespace n on n.oid = c.relnamespace "
                        f"where c.relkind in ('r', 'v', 'm') and has_schema_privilege(n.oid, 'USAGE') and n.nspname not in ('ibes', 'pg_catalog', 'information_schema') "
                        f"and c.relname ~* '{ANALYST_RE}' order by 1, 2 limit 120")
    log("  readable-schema relations elsewhere whose name looks like targets / recommendations / estimates (first 120):")
    log("  " + other if isinstance(other, str) else ("\n".join(fmt_frame(other, "    ")) if len(other) else "    none"))


def main(argv=None, db=None, out="data/ibes_probe.txt", raw="data/raw") -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--names", nargs="*", default=DEFAULT_NAMES)
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS, help="oftic / ticker values tried")
    ap.add_argument("--sedols", nargs="*", default=[], help="extra SEDOLs (the Global one is looked up automatically)")
    ap.add_argument("--isins", nargs="*", default=[])
    ap.add_argument("--gvkey", default=GVKEY, help="Compustat Global gvkey whose SEDOL / ISIN are used as cross-check keys")
    ap.add_argument("--schema", default="ibes", help="schema holding ptgdet / recddet (the account is denied tr_ibes behind `ibes`; try ibescorp)")
    ap.add_argument("--access-only", action="store_true", help="only map access: every ibes view, the schemas behind them, and any other analyst / target / estimate relation you may read")
    ap.add_argument("--from", dest="start", default="2026-01-01", help="first announce date exported")
    ap.add_argument("--since", default="2025-10-01", help="first announce date of the identity search")
    a = ap.parse_args(argv)
    check_safe([a.gvkey, a.start, a.since, a.schema], "arguments")
    PTG, REC = f"{a.schema}.ptgdet", f"{a.schema}.recddet"
    if db is None:
        from qap.wrds_client import connect
        db = connect()
    lines: list[str] = []

    def log(m=""):
        print(m, flush=True)
        lines.append(str(m))

    try_sql(db, "set statement_timeout = 90000")
    log(f"# I/B/E/S probe {dt.date.today()}   names: {' | '.join(a.names)}   tickers: {' '.join(a.tickers)}   export from {a.start}")

    if a.access_only:
        access_map(db, log)
        p = pathlib.Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        return 0
    log("\n## 1. TABLES AND PERMISSION")
    cat = try_sql(db, f"select c.relname as tbl, c.relkind as kind, cast(c.reltuples as bigint) as approx_rows, has_schema_privilege(n.oid, 'USAGE') as usage_ok, "
                      "has_table_privilege(c.oid, 'SELECT') as select_ok from pg_class c join pg_namespace n on n.oid = c.relnamespace "
                      "where n.nspname = '{a.schema}' and c.relkind in ('r', 'v', 'm') and c.relname ~* 'ptg|rec|(^|_)id|brok|name|ident|dly' order by 1")
    log("  " + cat if isinstance(cat, str) else ("\n".join(fmt_frame(cat)) if len(cat) else "  no matching ibes relation visible"))
    cols_of: dict[str, list[str]] = {}
    for t in (PTG, REC):
        r = try_sql(db, f"select * from {t} limit 1")
        log(f"  select {t}: " + ("OK" if not isinstance(r, str) else r))
        if not isinstance(r, str):
            c = columns(db, t, log)
            if c:
                cols_of[t] = c
                dc = date_col(c)
                if dc:
                    mm = try_sql(db, f"select min({dc}) as first_date, max({dc}) as last_date, count(*) as n from {t}")
                    log(f"  {t} coverage: " + (mm if isinstance(mm, str) else f"{mm['first_date'].iloc[0]} .. {mm['last_date'].iloc[0]}, {int(mm['n'].iloc[0]):,} rows"))

    log(f"\n## 2. IDENTIFIERS of gvkey {a.gvkey} in Compustat Global (cross-check keys)")
    ids: dict[str, list[str]] = {"sedol": list(a.sedols), "isin": list(a.isins)}
    gs = try_sql(db, f"select gvkey, iid, sedol, isin, exchg from {G_SECURITY} where gvkey = '{a.gvkey}' order by iid")
    if isinstance(gs, str):
        log("  " + gs)
    elif len(gs):
        log("\n".join(fmt_frame(gs)))
        ids["sedol"] += [str(x) for x in gs["sedol"].dropna()]
        ids["isin"] += [str(x) for x in gs["isin"].dropna()]
    else:
        log("  no security rows")

    ibes_tickers: dict[str, set] = {}
    log(f"\n## 3. MATCH (announce date >= {a.since}) by name prefix, ticker / oftic, sedol / isin / cusip")
    for t, cols in cols_of.items():
        cond = match_condition(cols, a.names, a.tickers, ids)
        if not cond:
            log(f"  {t}: no identifier column to search")
            continue
        r = try_sql(db, identity_sql(t, cols, cond, a.since))
        log(f"  {t}:")
        if isinstance(r, str):
            log("    " + r)
        elif not len(r):
            log("    no rows")
        else:
            log("\n".join(fmt_frame(r, "    ")))
            if "ticker" in r.columns:
                ibes_tickers[t] = {str(x) for x in r["ticker"].dropna()}
    log("  CHECK the names above: the export takes every row of the matched I/B/E/S tickers, so a ticker that belongs to another company would pollute it;"
        " rerun with --names / --tickers narrowed if one does")

    log(f"\n## 4. EXPORT (announce date >= {a.start})")
    raw_dir = pathlib.Path(raw)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for t, tag in ((PTG, "ptgdet"), (REC, "recddet")):
        tk = sorted(ibes_tickers.get(t, set()))
        if t not in cols_of or not tk:
            log(f"  {t}: nothing to export")
            continue
        df = try_sql(db, rows_sql(t, cols_of[t], tk, a.start))
        if isinstance(df, str):
            log(f"  {t}: {df}")
            continue
        path = raw_dir / f"ibes_{tag}_zai.csv"
        df.to_csv(path, index=False)
        log(f"\n  {t}: {len(df)} rows for ibes ticker(s) {' '.join(tk)} written to {path}")
        if len(df):
            log("\n".join(fmt_frame(compact(df), "    ")))
    p = pathlib.Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
