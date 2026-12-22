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
            "lot": int(r.SEM_LOT_UNITS) if pd.notna(r.SEM_LOT_UNITS) else None}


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
        out[sid] = {"entry": float(c.loc[t1000, "open"]) if t1000 in c.index else np.nan,
                    "last": float(closed.close.iloc[-1]) if len(closed) else np.nan,
                    "exit": float(c.loc[t1510, "close"]) if t1510 in c.index else np.nan}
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
    for r in rows:
        s = px.get(r["eq_id"], {})
        done = s.get("exit") == s.get("exit")       # 3:10 candle exists -> trade closed
        cur = s.get("exit") if done else s.get("last")
        sgn = 1 if r["Side"] == "CE" else -1
        r["Now" if not done else "Exit"] = cur
        r["Stock P&L %"] = round(sgn * (cur / r["Entry"] - 1) * 100, 2) if cur == cur and cur else np.nan
        r["Status"] = "Closed" if done else "Open"
        if r.get("opt_id"):
            q = px.get(r["opt_id"], {})
            oe, ox = q.get("entry", np.nan), q.get("exit") if done else q.get("last", np.nan)
            r["Opt entry"], r["Opt now/exit"] = oe, ox
            r["Option P&L %"] = round((ox / oe - 1) * 100, 1) if oe == oe and ox == ox and oe else np.nan
    return pd.DataFrame(rows)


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
def _rupee_cols(x):
    """Display only: hide entry/exit time, add Invested and P&L in rupees."""
    x = x.copy()
    if {"lot", "Opt entry", "Opt now/exit"} <= set(x.columns):
        lot = pd.to_numeric(x["lot"], errors="coerce")
        oe = pd.to_numeric(x["Opt entry"], errors="coerce")
        ox = pd.to_numeric(x["Opt now/exit"], errors="coerce")
        invested = lot * oe
        x["Invested (₹)"] = invested.round(0)
        x["P&L (₹)"] = (lot * (ox - oe)).round(0)   # current value - invested
        cols = [c for c in x.columns if c not in ("Invested (₹)", "P&L (₹)")]
        i = cols.index("Opt now/exit") + 1
        x = x[cols[:i] + ["Invested (₹)", "P&L (₹)"] + cols[i:]]
    # hide stock price columns and times on screen (Stock P&L % stays)
    return x.drop(columns=[c for c in ("Entry time", "Exit time", "Entry", "Now", "Exit")
                           if c in x.columns])


def _table(df, side):
    x = df[df.Side == side] if len(df) else df
    if x.empty:
        st.info("No CE picks (no watchlist stock was above VWAP at 9:55)." if side == "CE" else
                "No PE trades: NIFTY was not below its previous close at 9:55.")
        return
    cols = [c for c in ("Symbol", "Strict", "Why", "Entry", "Now", "Exit", "Stock P&L %", "Status",
                        "ATM option", "lot", "Opt entry", "Opt now/exit", "Option P&L %") if c in x.columns]
    x = _rupee_cols(x[cols])
    total_invested = pd.to_numeric(x["Invested (₹)"], errors="coerce").sum() if "Invested (₹)" in x.columns else None
    x = x.drop(columns=["Invested (₹)"], errors="ignore")   # not shown, only used for the total

    def tint(v):
        if isinstance(v, (int, float)) and v == v:
            return "color: #0a7d32" if v > 0 else "color: #b42318" if v < 0 else ""
        return ""
    rupee = [c for c in ("P&L (₹)",) if c in x.columns]
    dec = [c for c in x.select_dtypes("number").columns if c not in rupee and c != "lot"]
    sty = x.style.format("{:,.2f}", na_rep="-", subset=dec) if dec else x.style
    if "lot" in x.columns:
        sty = sty.format("{:,.0f}", na_rep="-", subset=["lot"])
    if rupee:
        sty = sty.format("{:+,.0f}", na_rep="-", subset=rupee)   # +54,963 / -8,333
    for c in ("Stock P&L %", "Option P&L %", "P&L (₹)"):
        if c in x.columns:
            sty = sty.map(tint, subset=[c])
    st.dataframe(sty, hide_index=True)
    s = pd.to_numeric(x["Stock P&L %"], errors="coerce").dropna()
    a, b, c, d, e = st.columns(5)
    a.metric("Avg stock P&L", f"{s.mean():+.2f}%" if len(s) else "-")
    b.metric("Winners", f"{int((s > 0).sum())}/{len(s)}" if len(s) else "-")
    if "Option P&L %" in x.columns:
        o = pd.to_numeric(x["Option P&L %"], errors="coerce").dropna()
        c.metric("Avg option P&L", f"{o.mean():+.1f}%" if len(o) else "-")
    if "P&L (₹)" in x.columns:
        r = pd.to_numeric(x["P&L (₹)"], errors="coerce").dropna()
        e.metric("Total P&L (₹)", f"{r.sum():+,.0f}" if len(r) else "-")
    if total_invested is not None:
        d.metric("Total invested (₹)", f"{total_invested:,.0f}")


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
    tab_ce, tab_pe, tab_wl, tab_h = st.tabs(["CE · Uptrend dip", "PE · RS short", "Watchlist", "History"])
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
        if is_local and (res.Status == "Closed").all():
            save_history(day, res)
        if HISTORY.exists():
            h = pd.read_csv(HISTORY)
            for side in ("CE", "PE"):
                x = h[h.Side == side]
                if len(x):
                    st.write(f"**{side}:** {len(x)} trades on {x.date.nunique()} days · win "
                             f"{(x['Stock P&L %'] > 0).mean() * 100:.0f}% · avg {x['Stock P&L %'].mean():+.2f}%")
            st.dataframe(h.sort_values("date", ascending=False), hide_index=True)
        else:
            st.caption("History is kept on a local run (data/two_strat_history.csv). "
                       "On the cloud, download today's table instead.")
        st.download_button("Download today's paper trades", res.drop(columns=["eq_id", "opt_id"], errors="ignore")
                           .to_csv(index=False), file_name=f"two_strat_{day}.csv", mime="text/csv")
