"""Paper section for two backtested intraday strategies (NO ORDERS ARE PLACED).

CE  UPTREND DIP BUY
    Watchlist from daily candles up to the previous session:
        EMA50 >= 5% above EMA200  and  5-day return <= -6%   (strict tag: 8% / -8%)
    Buy at the 10:00 candle open if the 9:55 candle closed above VWAP. Exit 3:10 candle close.
    Backtest (Dec 2025 - Dec 2026): 57% win, +0.30% per trade (strict: 62%, +0.61%).
PE  RELATIVE-STRENGTH SHORT (Nifty-down days only)
    If NIFTY's 9:55 close is below the previous close, short the 5 F&O stocks with the
    lowest (stock % change - Nifty % change) at the 10:00 candle open. Exit 3:10 candle close.
    Backtest: 56% win, +0.21% per trade.

Everything is rebuilt from Dhan candles, so the page can be opened at any time of day (or
after the close) and shows the same picks, entries and results: nothing has to be running
at 10:00. On a local run, closed days are also appended to data/two_strat_history.csv.

Used by dashboard.py:  two_strat.render(uni, is_local)
"""
import io
import os
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

import dhan_api
import paper_log
from dhan_api import ROOT, now_ist

API = "https://api.dhan.co/v2"
SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
NIFTY_ID = "13"
UP_MIN, DIP_MAX, UP_STRICT, DIP_STRICT = 5.0, -6.0, 8.0, -8.0
RS_PICKS = 5
PAUSE = 0.25
HISTORY = ROOT / "data" / "two_strat_history.csv"


# ---------------------------------------------------------------- credentials / HTTP
def _client_id():
    for name in ("CLIENT_ID", "client_id", "_client_id", "_CLIENT_ID", "DHAN_CLIENT_ID"):
        v = getattr(dhan_api, name, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    for fn in ("current_client_id", "client_id"):
        f = getattr(dhan_api, fn, None)
        if callable(f):
            try:
                v = f()
                if v:
                    return str(v)
            except Exception:
                pass
    try:
        v = st.secrets.get("DHAN_CLIENT_ID")
        if v:
            return str(v)
    except Exception:
        pass
    v = os.getenv("DHAN_CLIENT_ID") or os.getenv("CLIENT_ID")
    if v:
        return v
    env = ROOT / "config" / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and line.split("=", 1)[0].strip() in ("DHAN_CLIENT_ID", "CLIENT_ID"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _post(path, body):
    headers = {"access-token": dhan_api.current_token() or "", "client-id": _client_id() or "",
               "Content-Type": "application/json", "Accept": "application/json"}
    for i in range(3):
        r = requests.post(f"{API}{path}", json=body, headers=headers, timeout=30)
        if r.status_code == 429:
            time.sleep(1.5 * (i + 1))
            continue
        if r.status_code == 400:          # no data for the range (holiday, not listed yet)
            return {}
        r.raise_for_status()
        return r.json()
    return {}


def _to_df(js):
    if not js or not js.get("timestamp"):
        return pd.DataFrame()
    df = pd.DataFrame({k: js[k] for k in ("open", "high", "low", "close", "volume", "timestamp")})
    ts = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    if not ts.dt.hour.between(9, 15).mean() > 0.9:
        ts = pd.to_datetime(df["timestamp"], unit="s").dt.tz_localize("Asia/Kolkata")
    df["dt"] = ts.dt.tz_localize(None)
    return df.drop(columns="timestamp").set_index("dt").sort_index()


def intraday(sid, seg, ins, d_from, d_to):
    return _to_df(_post("/charts/intraday", {
        "securityId": str(sid), "exchangeSegment": seg, "instrument": ins, "interval": "5",
        "oi": False, "fromDate": f"{d_from} 09:15:00", "toDate": f"{d_to} 15:30:00"}))


def daily(sid, seg, ins, d_from, d_to):
    df = _to_df(_post("/charts/historical", {
        "securityId": str(sid), "exchangeSegment": seg, "instrument": ins, "expiryCode": 0,
        "oi": False, "fromDate": str(d_from), "toDate": str(d_to)}))
    if not df.empty:
        df.index = df.index.normalize()
    return df


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


# ---------------------------------------------------------------- cached building blocks
@st.cache_data(ttl=600, show_spinner=False)
def session_day(_tick):
    """Latest NIFTY session with candles (today in market hours, else the last session)."""
    n = intraday(NIFTY_ID, "IDX_I", "INDEX", date.today() - timedelta(days=7), date.today())
    if n.empty:
        raise RuntimeError("No NIFTY candles returned (token or API problem).")
    return str(n.index.max().date())


@st.cache_data(show_spinner=False)
def watchlist(day, symbols, eq_ids):
    """Daily context per F&O stock as of the session before `day`."""
    rows, d0 = [], pd.Timestamp(day)
    for sym, sid in zip(symbols, eq_ids):
        d = daily(sid, "NSE_EQ", "EQUITY", d0.date() - timedelta(days=420), d0.date())
        time.sleep(PAUSE)
        d = d[d.index < d0] if not d.empty else d
        if len(d) < 210:
            continue
        c = d.close
        rows.append({"symbol": sym, "eq_id": str(sid), "prev_close": float(c.iloc[-1]),
                     "ema50_vs_200": round((ema(c, 50).iloc[-1] / ema(c, 200).iloc[-1] - 1) * 100, 2),
                     "ret5": round((c.iloc[-1] / c.iloc[-6] - 1) * 100, 2)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def snapshot_10am(day, symbols, eq_ids, _ctx):
    """9:55 close, VWAP to 9:55 and 10:00 open for every stock. Raises (not cached) if too early."""
    d0 = pd.Timestamp(day)
    t955, t1000 = d0 + pd.Timedelta("9h55m"), d0 + pd.Timedelta("10h")
    n = intraday(NIFTY_ID, "IDX_I", "INDEX", d0.date(), d0.date())
    nd = daily(NIFTY_ID, "IDX_I", "INDEX", d0.date() - timedelta(days=15), d0.date())
    nd = nd[nd.index < d0]
    if n.empty or t1000 not in n.index or nd.empty:
        raise RuntimeError("10:00 candle not available yet.")
    n_chg = (float(n.loc[t955, "close"]) / float(nd.close.iloc[-1]) - 1) * 100
    prev = dict(zip(_ctx.symbol, _ctx.prev_close))
    rows = []
    for sym, sid in zip(symbols, eq_ids):
        c = intraday(sid, "NSE_EQ", "EQUITY", d0.date(), d0.date())
        time.sleep(PAUSE)
        if c.empty or t955 not in c.index or t1000 not in c.index or sym not in prev:
            continue
        x = c[c.index <= t955]
        tp = (x.high + x.low + x.close) / 3
        vwap = float((tp * x.volume).sum() / x.volume.sum()) if x.volume.sum() else np.nan
        c955 = float(c.loc[t955, "close"])
        rows.append({"symbol": sym, "eq_id": str(sid), "c955": c955, "vwap955": vwap,
                     "entry": float(c.loc[t1000, "open"]), "chg": (c955 / prev[sym] - 1) * 100})
    s = pd.DataFrame(rows)
    s["rs"] = s.chg - n_chg
    return s, round(n_chg, 3)


@st.cache_data(show_spinner=False)
def option_master(day):
    raw = requests.get(SCRIP_MASTER_URL, timeout=90).content
    sm = pd.read_csv(io.BytesIO(raw), low_memory=False,
                     usecols=["SEM_EXM_EXCH_ID", "SEM_INSTRUMENT_NAME", "SEM_SMST_SECURITY_ID",
                              "SEM_TRADING_SYMBOL", "SEM_STRIKE_PRICE", "SEM_OPTION_TYPE",
                              "SEM_EXPIRY_DATE", "SEM_LOT_UNITS"])
    o = sm[(sm.SEM_EXM_EXCH_ID == "NSE") & (sm.SEM_INSTRUMENT_NAME == "OPTSTK")].copy()
    o["und"] = o.SEM_TRADING_SYMBOL.astype(str).str.split("-").str[0]
    o["exp"] = pd.to_datetime(o.SEM_EXPIRY_DATE, errors="coerce").dt.normalize()
    return o


def atm(opts, symbol, spot, kind, day):
    o = opts[(opts.und == symbol) & (opts.SEM_OPTION_TYPE.astype(str).str.strip() == kind)
             & (opts.exp >= pd.Timestamp(day))]
    if o.empty:
        return None
    o = o[o.exp == o.exp.min()]
    r = o.iloc[(o.SEM_STRIKE_PRICE.astype(float) - spot).abs().argsort().iloc[0]]
    return {"opt_id": str(int(r.SEM_SMST_SECURITY_ID)), "ATM option": r.SEM_TRADING_SYMBOL,
            "lot": int(r.SEM_LOT_UNITS) if pd.notna(r.SEM_LOT_UNITS) else None,
            "strike": float(r.SEM_STRIKE_PRICE),
            "Option chart": tv_option_url(symbol, r.exp, kind, float(r.SEM_STRIKE_PRICE))}


def tv_option_url(symbol, expiry, kind, strike):
    """TradingView chart link for an NSE stock option, e.g. NSE:GAIL261229P190.
    Opens in TradingView; with Dhan connected as the broker there, you can trade from the chart."""
    try:
        tv = f"NSE:{symbol}{pd.Timestamp(expiry):%y%m%d}{'P' if kind == 'PE' else 'C'}{strike:g}"
        return "https://www.tradingview.com/chart/?symbol=" + requests.utils.quote(tv, safe="")
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=60, show_spinner=False)
def live_prices(day, ids_segs, _slot):
    """Entry (10:00 open), latest closed candle and 3:10 close for each instrument."""
    d0 = pd.Timestamp(day)
    t1000, t1510 = d0 + pd.Timedelta("10h"), d0 + pd.Timedelta("15h10m")
    out = {}
    for sid, seg, ins in ids_segs:
        c = intraday(sid, seg, ins, d0.date(), d0.date())
        time.sleep(PAUSE)
        if c.empty:
            continue
        closed = c[c.index <= now_ist().replace(tzinfo=None) - pd.Timedelta("5min")]
        held = closed[(closed.index >= t1000) & (closed.index <= t1510)]
        out[sid] = {"entry": float(c.loc[t1000, "open"]) if t1000 in c.index else np.nan,
                    "last": float(closed.close.iloc[-1]) if len(closed) else np.nan,
                    "exit": float(c.loc[t1510, "close"]) if t1510 in c.index else np.nan,
                    "hi": float(held.high.max()) if len(held) else np.nan,
                    "lo": float(held.low.min()) if len(held) else np.nan,
                    "path": ";".join(f"{t:%H%M}:{v:g}" for t, v in held.close.round(2).items())}
    return out


# Tradability rules, fixed 16 Dec 2026 before use (do not tune to results):
MIN_LOTS_PER_CANDLE = 10      # average of the 9:45, 9:50, 9:55 candles
CHECK_FROM = "9h30m"          # the 9:30-9:55 candles (6) must all have trades
MAX_FLAT_CANDLES = 2          # candles with high == low (single prints) among those 6
# 16 Dec 2026 correction: the "no half strike" check was removed. For lower-priced stocks strikes
# step by 2.5, so x.5 strikes are the normal ATM strikes (BANKINDIA 167.5, UNIONBANK 197.5 were
# liquid but marked No). Thin strikes are still caught by the volume / empty / single-print checks.


@st.cache_data(show_spinner=False)
def option_check(day, opts_lots):
    """Liquidity and 'already pumped' check for each ATM option, from its own 5-min candles
    up to 9:55 (previous sessions for the previous close). One call per option per day."""
    d0 = pd.Timestamp(day)
    t930, t945, t955 = d0 + pd.Timedelta(CHECK_FROM), d0 + pd.Timedelta("9h45m"), d0 + pd.Timedelta("9h55m")
    out = {}
    for oid, lot, strike in opts_lots:
        c = intraday(oid, "NSE_FNO", "OPTSTK", d0.date() - timedelta(days=7), d0.date())
        time.sleep(PAUSE)
        r = {"Tradable": "No: no candles", "Lots/candle": np.nan, "Premium jump %": np.nan, "_am_high": np.nan}
        if c.empty:
            out[oid] = r
            continue
        prev = c[c.index < d0]
        win = c[(c.index >= t930) & (c.index <= t955)]
        morning = c[(c.index >= d0 + pd.Timedelta("9h15m")) & (c.index <= t955)]
        r["_am_high"] = float(morning.high.max()) if len(morning) else np.nan
        last3 = c[(c.index >= t945) & (c.index <= t955)]
        lots = float(last3.volume.sum() / 3 / lot) if lot else np.nan
        missing = 6 - int((win.volume > 0).sum())
        flat = int((win.high == win.low).sum())
        if len(prev) and t955 in c.index:
            r["Premium jump %"] = round((float(c.loc[t955, "close"]) / float(prev.close.iloc[-1]) - 1) * 100)
        r["Lots/candle"] = round(lots, 1) if lots == lots else np.nan
        why = []
        if not lots >= MIN_LOTS_PER_CANDLE:
            why.append(f"{lots:.0f} lots/candle" if lots == lots else "no volume")
        if missing > 0:
            why.append(f"{missing} empty candles")
        if flat > MAX_FLAT_CANDLES:
            why.append(f"{flat} single-print candles")
        r["Tradable"] = "Yes" if not why else "No: " + ", ".join(why)
        out[oid] = r
    return out


# ---------------------------------------------------------------- picks
def build_picks(day, wl, snap, n_chg):
    picks = []
    ce = snap.merge(wl[(wl.ema50_vs_200 >= UP_MIN) & (wl.ret5 <= DIP_MAX)][["symbol", "ema50_vs_200", "ret5"]],
                    on="symbol")
    for r in ce[ce.c955 > ce.vwap955].itertuples():
        picks.append({"Side": "CE", "Symbol": r.symbol, "eq_id": r.eq_id,
                      "Strict": "Yes" if (r.ema50_vs_200 >= UP_STRICT and r.ret5 <= DIP_STRICT) else "",
                      "Why": f"EMA50/200 +{r.ema50_vs_200:.1f}%, 5d {r.ret5:+.1f}%, above VWAP",
                      "Entry": r.entry})
    if n_chg < 0:
        for r in snap.nsmallest(RS_PICKS, "rs").itertuples():
            picks.append({"Side": "PE", "Symbol": r.symbol, "eq_id": r.eq_id, "Strict": "",
                          "Why": f"stock {r.chg:+.2f}% vs Nifty {n_chg:+.2f}% (RS {r.rs:+.2f})",
                          "Entry": r.entry})
    return pd.DataFrame(picks)


def add_results(day, picks, opts):
    t = now_ist()
    slot = f"{t:%d %H}:{t.minute // 5 * 5:02d}"
    rows = []
    for p in picks.to_dict("records"):
        o = atm(opts, p["Symbol"], p["Entry"], p["Side"], day) if opts is not None else None
        p.update(o or {})
        rows.append(p)
    ids = tuple((r["eq_id"], "NSE_EQ", "EQUITY") for r in rows) + \
          tuple((r["opt_id"], "NSE_FNO", "OPTSTK") for r in rows if r.get("opt_id"))
    px = live_prices(day, ids, slot)
    chk = option_check(day, tuple((r["opt_id"], r.get("lot") or 0, r.get("strike"))
                                  for r in rows if r.get("opt_id")))
    for r in rows:
        s = px.get(r["eq_id"], {})
        done = s.get("exit") == s.get("exit")       # 3:10 candle exists -> trade closed
        cur = s.get("exit") if done else s.get("last")
        sgn = 1 if r["Side"] == "CE" else -1
        r["Now" if not done else "Exit"] = cur
        r["Stock P&L %"] = round(sgn * (cur / r["Entry"] - 1) * 100, 2) if cur == cur and cur else np.nan
        r["Status"] = "Closed" if done else "Open"
        r["_stock_path"] = s.get("path", "")
        r["Entry time"] = "10:00"
        r["Exit time"] = "15:15" if done else "-"
        if r.get("opt_id"):
            q = px.get(r["opt_id"], {})
            oe, ox = q.get("entry", np.nan), q.get("exit") if done else q.get("last", np.nan)
            r["Opt entry"], r["Opt now/exit"] = oe, ox
            r["Option P&L %"] = round((ox / oe - 1) * 100, 1) if oe == oe and ox == ox and oe else np.nan
            hi, lo = q.get("hi", np.nan), q.get("lo", np.nan)
            r["Opt peak %"] = round((hi / oe - 1) * 100, 1) if oe == oe and hi == hi and oe else np.nan
            r["Opt trough %"] = round((lo / oe - 1) * 100, 1) if oe == oe and lo == lo and oe else np.nan
            r.update(chk.get(r["opt_id"], {}))
            amh = r.pop("_am_high", np.nan)
            # Logged for the 20-session check (added 17 Dec 2026); NOT used as a filter.
            r["Entry vs AM high %"] = round(oe / amh * 100) if oe == oe and amh == amh and amh else np.nan
            r["_opt_path"] = q.get("path", "")
    return pd.DataFrame(rows)


def _read_uploaded_log(up, day):
    """Accept paper_log.csv, or a table export (Symbol, Stock P&L %, ...) which is merged into the saved log."""
    import re
    df = pd.read_csv(up, dtype={"date": str})
    if {"date", "side", "symbol"}.issubset(df.columns):
        return df
    if "Symbol" in df.columns:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", up.name or "")
        new = paper_log.normalise(df, day=m.group(1) if m else day)
        st.info(f"{up.name} is a table export, not paper_log.csv: added its {len(new)} closed trades "
                "to the saved log.")
        return paper_log.merge(paper_log.load(), new)
    raise ValueError("not a paper log or a table export")


def _paper_log_tab(day, res, is_local):
    """Running paper record. Local run: saved automatically. Cloud: upload log -> download updated log."""
    closed = (res.Status == "Closed").all()
    today = paper_log.normalise(res.assign(date=day)) if closed else None
    if is_local:
        log = paper_log.load()
        if today is not None:
            log = paper_log.merge(log, today)
            paper_log.save(log)
    else:
        up = st.file_uploader("Upload your paper_log.csv (keep the downloaded file as your record)",
                              type="csv", key="paper_log_upload")
        log = paper_log.load()
        if up is not None:
            try:
                log = _read_uploaded_log(up, day)
            except Exception as e:  # noqa: BLE001
                st.warning(f"Could not read {up.name}: {e}. Upload paper_log.csv (the file this tab "
                           "lets you download). Showing the log saved in the app instead.")
        if today is not None:
            log = paper_log.merge(log, today)
    if not closed:
        st.caption("Today's trades are still open; they are added after the 3:10 candle closes (~3:15).")
    elif today is not None:
        st.caption(f"Today ({day}): {len(today)} closed trades included.")
    sm = paper_log.summary(log) if len(log) else pd.DataFrame()
    for r in sm.to_dict("records"):
        st.write(f"**{r['side']}** · {r['sessions']} sessions, {r['trades']} trades · win {r['win_pct']:.0f}% · "
                 f"avg net {r['avg_net']:+.2f}% (gross {r['avg_gross']:+.2f}%, backtest {r['backtest_gross']:+.2f}%) · "
                 f"option avg {r['avg_option_pnl']:+.1f}% · stock/option same sign "
                 f"{r['stock_option_same_sign_pct']:.0f}%"
                 + (f" · tradable-only option avg {r['avg_option_pnl_tradable']:+.1f}% ({r['tradable_trades']} trades)"
                    if r.get("tradable_trades") else ""))
        st.caption(f"Status: {r['verdict']}")
    if len(log):
        bd = paper_log.am_high_breakdown(log)
        st.markdown("**Entry vs AM high % groups** (observation only, no filter; data from 18 Dec on)")
        if len(bd):
            st.dataframe(bd, hide_index=True)
            st.caption("Groups fixed 17 Dec 2026: below 80%, 80-90%, 90% and above. Judge at 20 sessions; "
                       "a few days per group means nothing.")
        else:
            st.caption("No trades with this column yet - it fills from the next session.")
        show = log.drop(columns=[c for c in ("stock_path", "opt_path") if c in log.columns]).copy()
        if {"side", "lot", "entry", "exit"} <= set(show.columns):
            sg = show["side"].map({"CE": 1, "PE": -1})
            lt = pd.to_numeric(show["lot"], errors="coerce")
            en = pd.to_numeric(show["entry"], errors="coerce")
            ex = pd.to_numeric(show["exit"], errors="coerce")
            show["futures_pnl_rs"] = (sg * lt * (ex - en) - lt * en * paper_log.COST_PCT / 100).round(0)
            if {"opt_entry", "opt_exit"} <= set(show.columns):
                show["option_pnl_rs"] = (lt * (pd.to_numeric(show["opt_exit"], errors="coerce")
                                               - pd.to_numeric(show["opt_entry"], errors="coerce"))).round(0)
                st.markdown("**Rupee view, 1 lot per trade** (display only; futures-equivalent = same stock entry/exit "
                            "less costs)")
                by = show.groupby("date")[["futures_pnl_rs", "option_pnl_rs"]].sum().sort_index(ascending=False)
                by.loc["TOTAL"] = by.sum()
                st.dataframe(by.style.format("{:+,.0f}", na_rep="-"))
        st.dataframe(show.sort_values(["date", "side"], ascending=[False, True]), hide_index=True)
        st.download_button("Download updated paper_log.csv", log.to_csv(index=False),
                           file_name="paper_log.csv", mime="text/csv")
    else:
        st.caption("No paper trades logged yet.")
    st.caption(f"Net = stock P&L minus {paper_log.COST_PCT}% costs. Verdict rules are fixed in src/paper_log.py "
               "(first verdict after 40 sessions per side).")


def save_history(day, res):
    try:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        keep = res.drop(columns=[c for c in ("eq_id", "opt_id") if c in res.columns]).copy()
        keep.insert(0, "date", day)
        if HISTORY.exists():
            old = pd.read_csv(HISTORY)
            keep = pd.concat([old[old.date != day], keep])
        keep.to_csv(HISTORY, index=False)
    except Exception as e:  # noqa: BLE001
        st.caption(f"History not saved: {e}")


# ---------------------------------------------------------------- UI
def _parse_path(txt):
    """'1000:3.75;1005:3.7' -> Series indexed by HH:MM."""
    if not isinstance(txt, str) or not txt:
        return pd.Series(dtype=float)
    pairs = [p.split(":") for p in txt.split(";") if ":" in p]
    return pd.Series({f"{k[:2]}:{k[2:]}": float(v) for k, v in pairs})


def _path_charts(x):
    """5-min P&L path since 10:00 for every pick: stock (in trade direction) and option."""
    stock, opt = {}, {}
    for r in x.to_dict("records"):
        sgn = 1 if r.get("Side") == "CE" else -1
        sp = _parse_path(r.get("_stock_path"))
        if len(sp) and r.get("Entry"):
            stock[r["Symbol"]] = (sgn * (sp / r["Entry"] - 1) * 100).round(2)
        op = _parse_path(r.get("_opt_path"))
        oe = r.get("Opt entry")
        if len(op) and oe == oe and oe:
            opt[r["Symbol"]] = ((op / oe - 1) * 100).round(1)
    if not stock and not opt:
        return
    with st.expander("5-min path since 10:00 (P&L %, every candle)"):
        if stock:
            st.caption("Stock P&L % in the trade direction")
            st.line_chart(pd.DataFrame(stock).sort_index())
        if opt:
            st.caption("Option P&L %")
            st.line_chart(pd.DataFrame(opt).sort_index())
        st.caption("Saved in the paper log after 3:15 (stock_path / opt_path columns).")


def _rupee_cols(x, side="PE"):
    """Display only. Adds Invested (lot x option entry) and P&L in rupees (lot x (now - entry)).
    Does not change the data used for the paper log."""
    x = x.copy()
    if {"lot", "Opt entry", "Opt now/exit"} <= set(x.columns):
        lot = pd.to_numeric(x["lot"], errors="coerce")
        oe = pd.to_numeric(x["Opt entry"], errors="coerce")
        ox = pd.to_numeric(x["Opt now/exit"], errors="coerce")
        x["Invested (₹)"] = (lot * oe).round(0)
        x["P&L (₹)"] = (lot * (ox - oe)).round(0)      # current value - invested
        cols = [c for c in x.columns if c not in ("Invested (₹)", "P&L (₹)")]
        i = cols.index("Opt now/exit") + 1
        x = x[cols[:i] + ["Invested (₹)", "P&L (₹)"] + cols[i:]]
    if {"lot", "Entry"} <= set(x.columns) and ({"Now", "Exit"} & set(x.columns)):
        # Futures-equivalent P&L (display only): 1 lot, same entry/exit as the stock, less paper-log costs.
        lot = pd.to_numeric(x["lot"], errors="coerce")
        ent = pd.to_numeric(x["Entry"], errors="coerce")
        cur = pd.Series(np.nan, index=x.index)
        for c in ("Now", "Exit"):
            if c in x.columns:
                cur = cur.fillna(pd.to_numeric(x[c], errors="coerce"))
        sgn = 1 if side == "CE" else -1
        x["Futures P&L (₹)"] = (sgn * lot * (cur - ent) - lot * ent * paper_log.COST_PCT / 100).round(0)
        if "P&L (₹)" in x.columns:
            cols = [c for c in x.columns if c != "Futures P&L (₹)"]
            i = cols.index("P&L (₹)") + 1
            x = x[cols[:i] + ["Futures P&L (₹)"] + cols[i:]]
    return x


def _table(df, side):
    x = df[df.Side == side] if len(df) else df
    if x.empty:
        st.info("No CE picks (no watchlist stock was above VWAP at 9:55)." if side == "CE" else
                "No PE trades: NIFTY was not below its previous close at 9:55.")
        return
    cols = [c for c in ("Symbol", "Tradable", "Option chart", "Lots/candle", "Premium jump %", "Entry vs AM high %", "Strict", "Entry time", "Entry",
                        "Now", "Exit time", "Exit", "Stock P&L %", "Status", "Why",
                        "ATM option", "lot", "Opt entry", "Opt now/exit", "Option P&L %",
                        "Opt peak %", "Opt trough %") if c in x.columns]
    x = _rupee_cols(x[cols], side)
    total_invested = (pd.to_numeric(x["Invested (₹)"], errors="coerce").sum()
                      if "Invested (₹)" in x.columns else None)
    # screen only: hide stock prices, times and Invested (kept in the log / used for the total)
    x = x.drop(columns=[c for c in ("Entry time", "Exit time", "Entry", "Now", "Exit", "Invested (₹)")
                        if c in x.columns])

    def tint(v):
        if isinstance(v, (int, float)) and v == v:
            return "color: #0a7d32" if v > 0 else "color: #b42318" if v < 0 else ""
        return ""
    sty = x.style.format(precision=2, na_rep="-")
    money = [c for c in ("P&L (₹)", "Futures P&L (₹)") if c in x.columns]
    if money:
        sty = sty.format("{:+,.0f}", na_rep="-", subset=money)   # +54,963 / -1,309
    if "lot" in x.columns:
        sty = sty.format("{:,.0f}", na_rep="-", subset=["lot"])
    for c in ("Stock P&L %", "Option P&L %", "Opt peak %", "Opt trough %", "P&L (₹)", "Futures P&L (₹)"):
        if c in x.columns:
            sty = sty.map(tint, subset=[c])
    if "Tradable" in x.columns:
        sty = sty.map(lambda v: "color: #0a7d32; font-weight: 600" if v == "Yes" else
                      "color: #b42318" if isinstance(v, str) and v.startswith("No") else "", subset=["Tradable"])
    cfg = {"Option chart": st.column_config.LinkColumn("Option chart", display_text="Open chart")} \
        if "Option chart" in x.columns else None
    st.dataframe(sty, hide_index=True, column_config=cfg)
    _path_charts(df[df.Side == side])
    s = pd.to_numeric(x["Stock P&L %"], errors="coerce").dropna()
    a, b, c, d, e, f = st.columns(6)
    a.metric("Avg stock P&L", f"{s.mean():+.2f}%" if len(s) else "-")
    b.metric("Winners", f"{int((s > 0).sum())}/{len(s)}" if len(s) else "-")
    if "Option P&L %" in x.columns:
        o = pd.to_numeric(x["Option P&L %"], errors="coerce").dropna()
        c.metric("Avg option P&L", f"{o.mean():+.1f}%" if len(o) else "-")
    if total_invested is not None:
        d.metric("Total invested (₹)", f"{total_invested:,.0f}")
    if "P&L (₹)" in x.columns:
        r = pd.to_numeric(x["P&L (₹)"], errors="coerce").dropna()
        e.metric("Total P&L (₹)", f"{r.sum():+,.0f}" if len(r) else "-")
    if "Futures P&L (₹)" in x.columns:
        fr = pd.to_numeric(x["Futures P&L (₹)"], errors="coerce").dropna()
        f.metric("Futures-equiv. (₹)", f"{fr.sum():+,.0f}" if len(fr) else "-")
    if "Tradable" in x.columns:
        ok = x[x["Tradable"] == "Yes"]
        st.caption(f"Tradable options: {len(ok)}/{len(x)}"
                   + (f" · their avg option P&L {pd.to_numeric(ok['Option P&L %'], errors='coerce').mean():+.1f}%"
                      if len(ok) else "")
                   + f". Rule (fixed): >= {MIN_LOTS_PER_CANDLE} lots per candle 9:45-9:55, trades in every "
                     f"9:30-9:55 candle, <= {MAX_FLAT_CANDLES} single-print candles. "
                     "Premium jump % = 9:55 premium vs previous close. Entry vs AM high % = 10:00 option entry as % "
                     "of its 9:15-9:55 high (logged only, not a filter). Still check the bid-ask spread "
                     "(<= 3%) in the option chain before buying.")


def render(uni, is_local):
    st.subheader("Paper strategies: CE Uptrend Dip Buy · PE Relative-Strength Short")
    st.caption("Backtested intraday rules, paper only. Entry = 10:00 candle open, exit = 3:10 candle "
               "close (~3:15). Rebuilt from candles, so it shows the same result whenever you open it.")
    t = now_ist()
    day = session_day(f"{t:%Y-%m-%d %H}:{t.minute // 10}")
    symbols = tuple(uni["symbol"].astype(str))
    eq_ids = tuple(uni["eq_id"].astype(str))
    with st.spinner("Daily data for the watchlist (once per day, ~1-2 min)..."):
        ctx = watchlist(day, symbols, eq_ids)
    wl = ctx[(ctx.ema50_vs_200 >= UP_MIN) & (ctx.ret5 <= DIP_MAX)].sort_values("ret5")
    st.write(f"**Session:** {day} · **CE watchlist:** {len(wl)} stocks "
             f"({', '.join(wl.symbol.head(12))}{' ...' if len(wl) > 12 else ''})")
    try:
        with st.spinner("10:00 snapshot of all F&O stocks (once per day, ~1-2 min)..."):
            snap, n_chg = snapshot_10am(day, symbols, eq_ids, ctx)
    except RuntimeError as e:
        st.info(f"Picks appear after 10:00. ({e})")
        return
    st.write(f"**NIFTY at 9:55:** {n_chg:+.2f}% vs previous close → "
             + ("PE side ACTIVE" if n_chg < 0 else "PE side OFF"))
    picks = build_picks(day, wl, snap, n_chg)
    if picks.empty:
        st.info("No picks today on either side.")
        return
    try:
        opts = option_master(day)
    except Exception as e:  # noqa: BLE001
        st.caption(f"Option contracts not loaded ({e}); showing stock P&L only.")
        opts = None
    res = add_results(day, picks, opts)
    tab_ce, tab_pe, tab_wl, tab_h = st.tabs(["CE · Uptrend dip", "PE · RS short", "Watchlist", "Paper log"])
    with tab_ce:
        _table(res, "CE")
        st.caption("Strict = EMA50 >= 8% above EMA200 and 5-day drop >= 8% (backtest 62% win, +0.61%). "
                   "All CE: 57% win, +0.30% per trade.")
    with tab_pe:
        _table(res, "PE")
        st.caption("Backtest: 56% win, +0.21% per trade on the stock (futures). "
                   "Option P&L is a paper reference from 5-minute candle prices.")
    with tab_wl:
        st.dataframe(wl.drop(columns=["eq_id"]), hide_index=True)
    with tab_h:
        _paper_log_tab(day, res, is_local)
