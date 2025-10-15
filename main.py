# Streamlit Crypto Live Dashboard + AI Trend Analysis
# -------------------------------------------------
# Features
# - Live prices (auto-refresh) for top cryptocurrencies
# - Sidebar: choose coins, base currency (EUR/USD), date range
# - Charts: price over selected period, 24h sparkline
# - AI analysis of trends (NO investment advice)
#
# How to run
# 1) Create a virtual env (recommended)
# 2) pip install -r requirements.txt
# 3) Set your OpenAI API key as an environment variable (optional for AI):
#       Linux/Mac: export OPENAI_API_KEY="sk-..."
#       Windows PS: setx OPENAI_API_KEY "sk-..." (restart terminal)
# 4) streamlit run app.py
#
# requirements.txt (create this file next to app.py):
#   streamlit>=1.38
#   requests>=2.32
#   pandas>=2.2
#   plotly>=5.24
#   python-dateutil>=2.9
#   openai>=1.51
#   numpy>=2.0
# -------------------------------------------------

import os
import time
from datetime import datetime, timedelta, date
from dateutil import tz
from typing import List, Dict, Any, Optional

import requests
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

# ===============
# Config & Styling
# ===============
st.set_page_config(
    page_title="Crypto Live • Trends",
    page_icon="📈",
    layout="wide",
)

HINT = """
ℹ️ Educational dashboard. Not financial advice. The AI section describes trends only and never tells you to buy/sell/hold.
Data via CoinGecko public API.
"""

st.markdown(
    """
    <style>
    .small { font-size: 0.85rem; color: #6b7280; }
    .ok   { color: #16a34a; }
    .bad  { color: #dc2626; }
    .muted{ color: #9ca3af; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================
# Helpers / API layer
# ==================
COINGECKO = "https://api.coingecko.com/api/v3"

@st.cache_data(ttl=1800)
def get_top_coins(vs_currency: str = "eur", per_page: int = 150) -> pd.DataFrame:
    """Fetch top coins by market cap with basic rate-limit handling.
    Reduced per_page for lighter calls. Retries on 429 with backoff.
    """
    url = f"{COINGECKO}/coins/markets"
    params = dict(
        vs_currency=vs_currency,
        order="market_cap_desc",
        per_page=min(per_page, 250),
        page=1,
        sparkline=False,
    )
    attempts, max_attempts, backoff = 0, 4, 1.5
    while True:
        attempts += 1
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429 and attempts < max_attempts:
            retry_after = r.headers.get("Retry-After")
            try:
                wait_s = float(retry_after) if retry_after else backoff ** attempts
            except Exception:
                wait_s = backoff ** attempts
            time.sleep(min(wait_s, 8))
            continue
        r.raise_for_status()
        data = r.json()
        df = pd.DataFrame(data)
        keep = [
            "id","symbol","name","current_price","market_cap","price_change_percentage_24h",
            "total_volume","high_24h","low_24h"
        ]
        return df[keep]

@st.cache_data(ttl=60)
def get_live_prices(coin_ids: List[str], vs_currency: str = "eur") -> pd.DataFrame:
    """Current prices for selected coins with basic rate-limit handling.
    - Normalizes order of coin_ids to improve cache hits
    - Retries on HTTP 429 using Retry-After header or exponential backoff
    """
    if not coin_ids:
        return pd.DataFrame()

    # Normalize input for stable cache key (avoid 429 due to unnecessary calls)
    norm_ids = sorted(list(dict.fromkeys(coin_ids)))

    url = f"{COINGECKO}/simple/price"
    params = {
        "ids": ",".join(norm_ids),
        "vs_currencies": vs_currency,
        "include_market_cap": "true",
        "include_24hr_change": "true",
        "include_24hr_vol": "true",
        "precision": "full",
    }

    # Simple retry loop for 429 Too Many Requests
    attempts = 0
    max_attempts = 4
    backoff = 1.5
    while True:
        attempts += 1
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429 and attempts < max_attempts:
            retry_after = r.headers.get("Retry-After")
            try:
                wait_s = float(retry_after) if retry_after else backoff ** attempts
            except Exception:
                wait_s = backoff ** attempts
            time.sleep(min(wait_s, 8))
            continue
        r.raise_for_status()
        js = r.json()
        rows = []
        for cid, v in js.items():
            rows.append({
                "id": cid,
                "price": v.get(vs_currency),
                "market_cap": v.get(f"{vs_currency}_market_cap"),
                "change_24h_pct": v.get(f"{vs_currency}_24h_change"),
                "volume_24h": v.get(f"{vs_currency}_24h_vol")
            })
        return pd.DataFrame(rows)

@st.cache_data(ttl=600)
def get_history_chart(coin_id: str, vs_currency: str, days: str = "30", interval: str = "") -> pd.DataFrame:
    """Market chart data: prices over time for last N days.
    days: '1','7','14','30','90','180','365','max'
    interval: '' or 'daily'
    """
    url = f"{COINGECKO}/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days}
    if interval:
        params["interval"] = interval
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    prices = js.get("prices", [])
    if not prices:
        return pd.DataFrame()
    df = pd.DataFrame(prices, columns=["ts_ms", "price"])
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms")
    df = df.drop(columns=["ts_ms"]).set_index("timestamp").sort_index()
    return df

@st.cache_data(ttl=3600)
def get_snapshot_on_date(coin_id: str, the_date: date) -> Optional[Dict[str, Any]]:
    """Historical snapshot for a specific date (local dd-mm-yyyy)."""
    url = f"{COINGECKO}/coins/{coin_id}/history"
    dmy = the_date.strftime("%d-%m-%Y")
    params = {"date": dmy, "localization": "false"}
    r = requests.get(url, params=params, timeout=30)
    if r.status_code != 200:
        return None
    return r.json()

# --------------
# Sidebar Controls
# --------------
st.sidebar.title("⚙️ Ρυθμίσεις")

base_ccy = st.sidebar.radio("Νόμισμα βάσης", ["eur","usd"], index=0, format_func=lambda x: x.upper())

with st.sidebar.expander("Επιλογή κρυπτονομισμάτων", expanded=True):
    try:
        top_df = get_top_coins(vs_currency=base_ccy)
    except Exception as e:
        st.sidebar.error(f"Αποτυχία φόρτωσης λίστας κρυπτονομισμάτων (rate limit). Δοκίμασε ξανά σε λίγο: {e}")
        top_df = pd.DataFrame([{"id":"bitcoin","symbol":"btc","name":"Bitcoin"},{"id":"ethereum","symbol":"eth","name":"Ethereum"}])
    coin_options = {f"{row['name']} ({row['symbol'].upper()})": row["id"] for _, row in top_df.iterrows()}
    selected = st.multiselect(
        "Διάλεξε νομίσματα (Top by mcap)",
        options=list(coin_options.keys()),
        default=[lbl for lbl, cid in list(coin_options.items())[:2]] or ["Bitcoin (BTC)", "Ethereum (ETH)"]
    )
    selected_ids = [coin_options[lbl] for lbl in selected if lbl in coin_options]

refresh_sec = st.sidebar.slider("Auto-refresh (δευτ.)", min_value=30, max_value=300, value=60, step=10)
st.sidebar.caption("⚠️ Για να αποφεύγονται περιορισμοί του CoinGecko, προτίμησε ≥60s και λίγα επιλεγμένα coins.")
_ = st.sidebar.empty()

with st.sidebar.expander("Ημερομηνίες"):
    mode = st.radio("Λειτουργία χρόνου", ["Τελευταίες ημέρες","Στιγμιότυπο ημερομηνίας"], index=0)
    if mode == "Τελευταίες ημέρες":
        days_map = {"1 ημέρα": "1", "7 ημέρες": "7", "30 ημέρες": "30", "90 ημέρες": "90", "365 ημέρες": "365", "Max": "max"}
        days_label = st.selectbox("Περίοδος", list(days_map.keys()), index=2)
        days = days_map[days_label]
    else:
        snap_date = st.date_input("Στιγμιότυπο για ημερομηνία", value=date.today()-timedelta(days=7), max_value=date.today())

do_ai = st.sidebar.checkbox("AI ανάλυση τάσεων", value=True)

# Trigger autorefresh
try:
    from streamlit_autorefresh import st_autorefresh as _st_autorefresh  # optional helper
except Exception:
    _st_autorefresh = None

if _st_autorefresh:
    _st_autorefresh(interval=refresh_sec*1000, key="autorefresh")
else:
    st.sidebar.caption("Η αυτόματη ανανέωση λειτουργεί με την αλληλεπίδραση της σελίδας (fallback mode).")

# ============
# Header
# ============
st.title("📈 Crypto Live Prices & Trends")
st.caption(HINT)

if not selected_ids:
    st.info("Διάλεξε τουλάχιστον ένα crypto από το sidebar.")
    st.stop()

# ============
# Live Prices
# ============
col1, col2 = st.columns([3,2])
with col1:
    st.subheader("Τρέχουσες τιμές (live)")
    try:
        live_df = get_live_prices(selected_ids, vs_currency=base_ccy)
        merged = live_df.merge(top_df[["id","name","symbol"]], on="id", how="left")
        merged["symbol"] = merged["symbol"].str.upper()
        merged["change_24h_pct"] = merged["change_24h_pct"].astype(float)
        merged = merged.sort_values("market_cap", ascending=False)
        show_df = merged[["name","symbol","price","change_24h_pct","market_cap","volume_24h"]]
        show_df.columns = ["Name","Symbol",f"Price ({base_ccy.upper()})","24h %","Market Cap","24h Volume"]
        st.dataframe(show_df, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Αποτυχία φόρτωσης live τιμών: {e}")

with col2:
    st.subheader("Γρήγορα στατιστικά 24h")
    if 'merged' in locals() and not merged.empty:
        up = (merged["change_24h_pct"] > 0).sum()
        down = (merged["change_24h_pct"] <= 0).sum()
        avg_change = merged["change_24h_pct"].mean()

        m1, m2, m3 = st.columns(3)
        m1.metric("Ανοδικά", int(up))
        m2.metric("Πτωτικά", int(down))
        m3.metric("Μέση % μεταβολή", f"{avg_change:+.2f}%")

# ============
# Charts & History
# ============
st.subheader("Ιστορικά διαγράμματα")

if 'days' in locals():
    for cid in selected_ids:
        name = top_df.loc[top_df['id']==cid, 'name'].iloc[0]
        df = get_history_chart(cid, vs_currency=base_ccy, days=days, interval="daily" if days not in ("1","max") else "")
        if df.empty:
            st.warning(f"Δεν υπάρχουν δεδομένα για {name}.")
            continue
        fig = px.line(df.reset_index(), x="timestamp", y="price", title=f"{name} — {days} ημέρες")
        fig.update_layout(height=320, margin=dict(l=10,r=10,t=45,b=10))
        st.plotly_chart(fig, use_container_width=True)
else:
    # snapshot mode
    snap_cols = st.columns(len(selected_ids))
    for idx, cid in enumerate(selected_ids):
        name = top_df.loc[top_df['id']==cid, 'name'].iloc[0]
        with snap_cols[idx]:
            js = get_snapshot_on_date(cid, snap_date)
            if not js:
                st.warning(f"{name}: Δεν βρέθηκε στιγμιότυπο για {snap_date}.")
                continue
            market_data = js.get("market_data", {})
            price = market_data.get("current_price", {}).get(base_ccy)
            mcap = market_data.get("market_cap", {}).get(base_ccy)
            st.metric(f"{name}", f"{price} {base_ccy.upper()}" if price else "-", help=f"Market Cap: {mcap} {base_ccy.upper()}" if mcap else None)

# ============
# AI Trend Analysis (No Advice)
# ============
st.subheader("AI ανάλυση τάσεων (χωρίς συμβουλές)")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if do_ai and OPENAI_API_KEY:
    try:
        # Prepare a compact summary table for the model
        context_rows = []
        if 'live_df' in locals() and not live_df.empty:
            for _, row in merged.iterrows():
                context_rows.append({
                    "name": row["name"],
                    "symbol": row["symbol"],
                    "price": float(row["price"]) if row["price"] is not None else None,
                    "change_24h_pct": float(row["change_24h_pct"]) if row["change_24h_pct"] is not None else None,
                    "mcap": float(row["market_cap"]) if row["market_cap"] is not None else None,
                    "vol24h": float(row["volume_24h"]) if row["volume_24h"] is not None else None,
                })
        chart_summaries = []
        if 'days' in locals():
            for cid in selected_ids:
                df = get_history_chart(cid, vs_currency=base_ccy, days=days, interval="daily" if days not in ("1","max") else "")
                if df.empty:
                    continue
                # Compute simple stats
                ret = (df["price"].iloc[-1] / df["price"].iloc[0] - 1) * 100
                vol = df["price"].pct_change().std() * np.sqrt(len(df)) * 100
                chart_summaries.append({
                    "coin_id": cid,
                    "period_days": days,
                    "return_pct": float(ret),
                    "volatility_pct": float(vol)
                })

        # Build prompt
        system = (
            "You are a neutral financial data explainer. Summarize price trends, volatility, momentum and notable patterns. "
            "NEVER give advice or recommendations. Do not say buy/sell/hold, do not imply expected future returns. Keep it concise, factual, and safe."
        )
        user_prompt = {
            "base_currency": base_ccy,
            "live_snapshot": context_rows,
            "historical_stats": chart_summaries,
            "period": days if 'days' in locals() else f"snapshot@{snap_date.isoformat()}"
        }

        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        msg = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),
            temperature=0.2,
            messages=[
                {"role":"system","content":system},
                {"role":"user","content":str(user_prompt)}
            ],
        )
        text = msg.choices[0].message.content
        # Safety: strip any advice-y phrasing just in case
        banned = ["buy", "sell", "hold", "recommend", "should ", "invest", "investment", "allocate", "position"]
        safe_text = text
        for b in banned:
            safe_text = safe_text.replace(b, "**[redacted]**")
        st.write(safe_text)
    except Exception as e:
        st.warning(f"Η AI ανάλυση προσωρινά δεν είναι διαθέσιμη: {e}")
else:
    st.info("Για AI ανάλυση, όρισε μεταβλητή περιβάλλοντος OPENAI_API_KEY. Η ανάλυση δεν περιέχει επενδυτικές συμβουλές.")

# Footer
st.markdown("<hr/>", unsafe_allow_html=True)
st.caption("© {} Crypto Trends Demo • Data: CoinGecko • Built with Streamlit".format(datetime.now().year))


