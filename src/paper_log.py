"""Paper-trade log for the two paper strategies (CE Uptrend Dip Buy, PE Relative-Strength Short).

One row per closed paper trade in data/paper_log.csv. Nothing here places orders.

Ways to add a day:
  * Local run of the dashboard: closed days are appended automatically.
  * Cloud / phone: in the "Paper log" tab, upload your current paper_log.csv; the app adds
    today's closed trades and gives you the updated file to download (the cloud disk is wiped
    on every restart, so the file you keep is the record).
  * Command line (laptop), from any export of the table:
        python src/paper_log.py add path/to/export.csv [--date 2026-12-14]
        python src/paper_log.py summary

The decision rules below were written on 14 Dec 2026, BEFORE any paper results beyond day 1,
so they cannot be tuned to the results. Do not change them after looking at the log.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "paper_log.csv"

COST_PCT = 0.11          # round trip on the stock: 0.05% charges + 0.03% slippage per side
COLUMNS = ["date", "side", "symbol", "strict", "entry", "exit", "stock_pnl", "net_pnl",
           "option", "lot", "opt_entry", "opt_exit", "opt_pnl", "opt_peak", "opt_trough",
           "tradable", "lots_per_candle", "premium_jump", "entry_vs_am_high", "why", "stock_path", "opt_path"]

# ---- pre-registered decision rules (frozen 14 Dec 2026) ----
BACKTEST = {"CE": 0.30, "PE": 0.21}   # backtest gross % per trade on the stock
MIN_SESSIONS = 40                     # first verdict after 40 sessions with trades on that side
MAX_SESSIONS = 60                     # final verdict by 60 (or extend to 100 if inconclusive)
PASS_T = 2.0                          # day-clustered t of NET daily mean
PASS_WIN = 52.0                       # % of trades with positive net P&L


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def normalise(df, day=None, side=None):
    """Accept the dashboard download (has Side) or the table-toolbar export (no Side / date)."""
    d = df.copy()
    lower = {c.lower(): c for c in d.columns}
    if "date" not in lower:
        if day is None:
            raise ValueError("No date column: pass the session date (YYYY-MM-DD).")
        d["date"] = str(day)
    if "Side" not in d.columns and "side" not in lower:
        if side:
            d["Side"] = side
        elif "ATM option" in d.columns:
            d["Side"] = d["ATM option"].astype(str).str.extract(r"-(CE|PE)$")[0]
        if d.get("Side") is None or d["Side"].isna().any():
            raise ValueError("Cannot tell CE from PE: pass side=CE or side=PE.")
    if "Status" in d.columns:
        d = d[d["Status"].astype(str) == "Closed"]
    out = pd.DataFrame({
        "date": d[lower.get("date", "date")].astype(str).str[:10],
        "side": d.get("Side", d.get("side")),
        "symbol": d["Symbol"],
        "strict": d.get("Strict", "").fillna("") if "Strict" in d else "",
        "entry": _num(d["Entry"]),
        "exit": _num(d["Exit"]) if "Exit" in d else np.nan,
        "stock_pnl": _num(d["Stock P&L %"]),
        "option": d.get("ATM option", ""),
        "lot": _num(d["lot"]) if "lot" in d else np.nan,
        "opt_entry": _num(d["Opt entry"]) if "Opt entry" in d else np.nan,
        "opt_exit": _num(d["Opt now/exit"]) if "Opt now/exit" in d else np.nan,
        "opt_pnl": _num(d["Option P&L %"]) if "Option P&L %" in d else np.nan,
        "opt_peak": _num(d["Opt peak %"]) if "Opt peak %" in d else np.nan,
        "opt_trough": _num(d["Opt trough %"]) if "Opt trough %" in d else np.nan,
        "tradable": d["Tradable"] if "Tradable" in d else "",
        "lots_per_candle": _num(d["Lots/candle"]) if "Lots/candle" in d else np.nan,
        "premium_jump": _num(d["Premium jump %"]) if "Premium jump %" in d else np.nan,
        "entry_vs_am_high": _num(d["Entry vs AM high %"]) if "Entry vs AM high %" in d else np.nan,
        "stock_path": d["_stock_path"] if "_stock_path" in d else "",
        "opt_path": d["_opt_path"] if "_opt_path" in d else "",
        "why": d.get("Why", ""),
    })
    out["net_pnl"] = (out.stock_pnl - COST_PCT).round(2)
    return out[COLUMNS].dropna(subset=["stock_pnl"])


def merge(log, new):
    """Add new rows; a (date, side, symbol) already in the log is replaced, never duplicated."""
    if log is None or log.empty:
        out = new
    else:
        key = ["date", "side", "symbol"]
        old = log[~log.set_index(key).index.isin(new.set_index(key).index)]
        out = pd.concat([old, new], ignore_index=True)
    out = out.reindex(columns=COLUMNS)
    return out.sort_values(["date", "side", "symbol"]).reset_index(drop=True)


def load(path=LOG):
    path = Path(path)
    return pd.read_csv(path, dtype={"date": str}) if path.exists() else pd.DataFrame(columns=COLUMNS)


def save(log, path=LOG):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False)


def _max_drawdown(daily):
    eq = daily.cumsum()
    return float((eq - eq.cummax()).min()) if len(eq) else np.nan


def side_stats(log, side):
    x = log[log.side == side].copy()
    if x.empty:
        return None
    for c in ("stock_pnl", "net_pnl", "opt_pnl"):
        x[c] = _num(x[c])
    daily = x.groupby("date").net_pnl.mean()
    n = len(daily)
    sd = daily.std(ddof=1) if n > 1 else np.nan
    t = daily.mean() / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan
    trimmed = daily.drop(daily.nlargest(3).index).mean() if n > 5 else np.nan
    months = daily.groupby(pd.to_datetime(daily.index).to_period("M")).mean()
    o = x.dropna(subset=["opt_pnl"])
    t_ok = o[o.get("tradable", pd.Series(dtype=str)).astype(str) == "Yes"] if "tradable" in o else o.iloc[0:0]
    agree = ((o.stock_pnl > 0) == (o.opt_pnl > 0)).mean() * 100 if len(o) else np.nan
    s = {
        "side": side, "sessions": n, "trades": len(x),
        "win_pct": (x.net_pnl > 0).mean() * 100,
        "avg_gross": x.stock_pnl.mean(), "avg_net": x.net_pnl.mean(),
        "daily_mean_net": daily.mean(), "t_net": t,
        "ci95_low": daily.mean() - 1.96 * sd / np.sqrt(n) if n > 1 else np.nan,
        "ci95_high": daily.mean() + 1.96 * sd / np.sqrt(n) if n > 1 else np.nan,
        "net_without_best3_days": trimmed,
        "months_positive": f"{int((months > 0).sum())}/{len(months)}",
        "max_drawdown_pct": _max_drawdown(daily),
        "avg_option_pnl": o.opt_pnl.mean() if len(o) else np.nan,
        "stock_option_same_sign_pct": agree,
        "tradable_trades": len(t_ok),
        "avg_option_pnl_tradable": t_ok.opt_pnl.mean() if len(t_ok) else np.nan,
        "backtest_gross": BACKTEST[side],
    }
    s["verdict"] = verdict(s)
    return s


def verdict(s):
    """Apply the frozen rules. Returns a short plain-language status."""
    n = s["sessions"]
    if n < MIN_SESSIONS:
        return f"Collecting ({n}/{MIN_SESSIONS} sessions) - no conclusion yet"
    passes = (s["t_net"] >= PASS_T and s["win_pct"] >= PASS_WIN
              and s["net_without_best3_days"] > 0
              and int(s["months_positive"].split("/")[0]) * 2 > int(s["months_positive"].split("/")[1]))
    if passes:
        return "PASS on stock P&L - next: check option fills (see plan)"
    if s["daily_mean_net"] <= 0 or s["ci95_high"] < BACKTEST[s["side"]] - COST_PCT:
        return "FAIL - stop this side (net <= 0 or clearly below backtest)"
    if n >= MAX_SESSIONS:
        return "Inconclusive at 60 - extend to 100 sessions, no real money"
    return f"Inconclusive ({n} sessions) - keep collecting to {MAX_SESSIONS}"


AM_HIGH_GROUPS = [(-np.inf, 80, "below 80%"), (80, 90, "80-90%"), (90, np.inf, "90% and above")]  # fixed 17 Dec 2026


def am_high_breakdown(log):
    """Option/stock results by 'Entry vs AM high %' group (rows logged from 18 Dec 2026 on).
    Observation only: groups were fixed before any data, nothing here filters trades."""
    x = log.copy()
    for c in ("stock_pnl", "net_pnl", "opt_pnl", "entry_vs_am_high"):
        x[c] = _num(x[c]) if c in x else np.nan
    x = x.dropna(subset=["entry_vs_am_high", "opt_pnl"])
    rows = []
    for side in ("CE", "PE", "All"):
        y = x if side == "All" else x[x.side == side]
        if y.empty:
            continue
        groups = [("No filter (all)", y)] + [(name, y[(y.entry_vs_am_high >= lo) & (y.entry_vs_am_high < hi)])
                                             for lo, hi, name in AM_HIGH_GROUPS]
        for name, g in groups:
            rows.append({"side": side, "group": name, "trades": len(g), "days": g.date.nunique(),
                         "avg_option_pnl": round(g.opt_pnl.mean(), 1) if len(g) else np.nan,
                         "option_win_pct": round((g.opt_pnl > 0).mean() * 100) if len(g) else np.nan,
                         "avg_stock_net": round(g.net_pnl.mean(), 2) if len(g) else np.nan})
    return pd.DataFrame(rows)


def summary(log):
    rows = [s for s in (side_stats(log, "CE"), side_stats(log, "PE")) if s]
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add an exported table to the log")
    a.add_argument("csv")
    a.add_argument("--date", help="session date YYYY-MM-DD (default: from the file name)")
    a.add_argument("--side", choices=["CE", "PE"])
    a.add_argument("--log", default=str(LOG))
    s = sub.add_parser("summary", help="print the running summary")
    s.add_argument("--log", default=str(LOG))
    args = ap.parse_args(argv)
    log = load(args.log)
    if args.cmd == "add":
        day = args.date
        if not day:
            m = re.search(r"(\d{4}-\d{2}-\d{2})", Path(args.csv).name)
            day = m.group(1) if m else None
        new = normalise(pd.read_csv(args.csv), day=day, side=args.side)
        log = merge(log, new)
        save(log, args.log)
        print(f"added {len(new)} closed trades for {day}; log now {len(log)} trades on {log.date.nunique()} days")
    pd.set_option("display.width", 200)
    sm = summary(log)
    print(sm.T.to_string(header=False) if len(sm) else "log is empty")


if __name__ == "__main__":
    sys.exit(main())
