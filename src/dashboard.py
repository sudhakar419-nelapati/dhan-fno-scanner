"""Paper dashboard for two backtested intraday strategies (NO ORDERS ARE PLACED).

    CE  Uptrend Dip Buy
    PE  Relative-Strength Short (Nifty-down days only)

Rules and backtest notes are in two_strat.py. The old momentum scanner page is kept as
src/dashboard_scanner.py (not used by the app).

Local:  streamlit run src/dashboard.py   (credentials from config/.env, no password)
Cloud:  Streamlit Community Cloud, main file src/dashboard.py, with these Secrets:
            APP_PASSWORD   = "..."   required, the page is locked without it
            DHAN_CLIENT_ID = "..."
        The daily Dhan access token is pasted into the sidebar after signing in.
"""
import hashlib
import hmac
import sys
import time
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dhan_api  # noqa: E402
import two_strat  # noqa: E402
from dhan_api import ROOT, DhanError, now_ist  # noqa: E402
from universe import load_universe  # noqa: E402

st.set_page_config(page_title="CE / PE Paper Strategies", layout="wide")

IS_LOCAL = (ROOT / "config" / ".env").exists()


def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file at all (normal on a local run)
        return None


# ---------------------------------------------------------------- password gate
password = secret("APP_PASSWORD")
if not password and not IS_LOCAL:
    st.error("This app is locked: add APP_PASSWORD to the app's Secrets, then reboot it.")
    st.stop()
if password and not st.session_state.get("signed_in"):
    st.title("CE / PE Paper Strategies")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), str(password).encode()):
            st.session_state["signed_in"] = True
            st.rerun()
        time.sleep(2)  # slows down guessing
        st.error("Wrong password.")
    st.stop()

# ---------------------------------------------------------------- Dhan credentials
dhan_api.set_credentials(client_id=secret("DHAN_CLIENT_ID"))
if not dhan_api.current_token() and secret("DHAN_ACCESS_TOKEN"):
    dhan_api.set_credentials(token=secret("DHAN_ACCESS_TOKEN"))


@st.cache_data(ttl=300, show_spinner=False)
def token_status(fingerprint):
    """(ok, message, expiry text). Keyed by a hash of the token, so a new token is checked at once."""
    try:
        validity = dhan_api.profile().get("tokenValidity")
        return True, f"Token valid till {validity or 'unknown'}", validity
    except DhanError as e:
        return False, str(e), None


RENEW_AFTER_HOUR = 14      # renew once a day after 14:00 IST, so the token outlasts next morning
RENEW_IF_UNDER_MIN = 60    # and at any time when less than an hour is left


def renew_due(validity):
    """True when the token should be renewed now. `validity` is Dhan's 'dd/mm/yyyy HH:MM' (IST)."""
    try:
        expiry = datetime.strptime(validity.strip(), "%d/%m/%Y %H:%M")
    except (AttributeError, ValueError):
        return False
    now = now_ist().replace(tzinfo=None)
    if expiry <= now:
        return False
    if expiry - now < timedelta(minutes=RENEW_IF_UNDER_MIN):
        return True
    tomorrow_cutoff = datetime.combine(now.date() + timedelta(days=1), dtime(RENEW_AFTER_HOUR))
    return now.hour >= RENEW_AFTER_HOUR and expiry < tomorrow_cutoff


def auto_renew(validity):
    """Renew when due. A failed attempt is retried at most every 10 minutes."""
    since_fail, _, _ = dhan_api.renew_status()
    if not renew_due(validity) or (since_fail is not None and since_fail < 600):
        return
    try:
        dhan_api.renew_token(dhan_api.current_token())
    except DhanError:
        return
    token_status.clear()
    st.rerun()


def fingerprint():
    return hashlib.sha256((dhan_api.current_token() or "").encode()).hexdigest()[:16]


st.title("CE / PE Paper Strategies")

with st.sidebar:
    auto = st.checkbox("Auto-refresh", value=True)
    every = st.number_input("Refresh every (sec)", 60, 900, 120, 30)
    if st.button("Refresh now"):
        two_strat.live_prices.clear()
    if st.button("Rebuild today's picks (slow)"):
        two_strat.watchlist.clear()
        two_strat.snapshot_10am.clear()
        two_strat.live_prices.clear()

    st.divider()
    token_ok, token_msg, token_validity = (
        token_status(fingerprint()) if dhan_api.current_token() else (False, "No token yet", None))
    if token_ok:
        auto_renew(token_validity)
    (st.success if token_ok else st.warning)(token_msg)
    _, renew_error, renewed_at = dhan_api.renew_status()
    if renew_error:
        st.warning(f"Auto-renew failed: {renew_error}")
    elif renewed_at:
        st.caption(f"Auto-renewed at {renewed_at} IST")
    with st.form("token_form", clear_on_submit=True):
        new_token = st.text_input("New Dhan access token", type="password")
        if st.form_submit_button("Save token") and new_token.strip():
            dhan_api.set_credentials(token=new_token)
            dhan_api.save_token_locally(new_token.strip())   # keeps config/.env in step
            st.cache_data.clear()
            st.rerun()

if not token_ok:
    st.info("Paste today's Dhan access token in the sidebar. Generate it at web.dhan.co "
            "under My Profile > Access DhanHQ APIs; it lasts 24 hours.")
    st.stop()


@st.cache_data(show_spinner="Loading F&O universe...")
def _universe(day):
    return load_universe()


try:
    uni = _universe(str(now_ist().date()))
    two_strat.render(uni, IS_LOCAL)
except DhanError as e:
    st.error(f"Dhan API error: {e}")
    st.caption("HTTP 401 or DH-901 usually means the access token has expired: "
               "paste a new one in the sidebar.")
except Exception as e:  # noqa: BLE001
    st.error(f"Error: {str(e)[:300]}")
    st.caption("If this says 401 / Unauthorized, the token or client id is not being picked up.")

with st.expander("Strategy rules"):
    st.markdown(
        "**CE - Uptrend Dip Buy**  \n"
        "Watchlist (daily, up to yesterday): EMA50 at least 5% above EMA200 and 5-day return of -6% or worse. "
        "At 10:00 buy those whose 9:55 candle closed above VWAP. Exit at the 3:10 candle close. "
        "Strict tag = 8% / -8%. Backtest: 57% win, +0.30% per trade (strict 62%, +0.61%).\n\n"
        "**PE - Relative-Strength Short**  \n"
        "Only if NIFTY's 9:55 close is below the previous close. Short the 5 F&O stocks with the lowest "
        "(stock % change - Nifty % change) at the 10:00 open. Exit at the 3:10 candle close. "
        "Backtest: 56% win, +0.21% per trade.\n\n"
        "Paper only. Stock P&L is the real test; option P&L is a reference from 5-minute candles.")

if auto:
    st.session_state["_finished_at"] = time.time()
    t = now_ist()
    market = dtime(9, 15) <= t.time() <= dtime(15, 35) and t.weekday() < 5
    interval = int(every) if market else max(int(every), 900)

    @st.fragment(run_every=interval)
    def _auto_refresh():
        if time.time() - st.session_state["_finished_at"] >= interval - 2:
            st.rerun()

    _auto_refresh()
