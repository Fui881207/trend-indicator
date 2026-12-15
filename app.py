"""
Streamlit Web Dashboard for Weekly Trend Judge Bot (v2)
=======================================================
Upgrades:
- Live Option-Chain Implied Move (ATM Straddle) + Earnings Calendar Warning
- Support & Resistance (S1-S3 / R1-R3) detection plotted directly on the chart
- Sidebar Safety Margin selector (Standard ~85% OTM vs Conservative ~90% OTM)
- Multi-Ticker Watchlist Scanner sorted by strongest Trend Score

Upload alongside `weekly_trend_judge_bot.py` and `requirements.txt` to GitHub
and deploy on Streamlit Community Cloud (share.streamlit.io).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from weekly_trend_judge_bot import (
    compute_daily_indicators,
    evaluate_bot,
    fetch_latest_data,
    score_weekly_trend,
)

st.set_page_config(
    page_title="Weekly Options Trend Judge",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Weekly Options Trend Judge Bot")
st.caption(
    "5-Factor weekly trend scoring (-5 to +5), Support/Resistance levels, live options "
    "implied move, and multi-ticker watchlist scanner. Educational use only—not financial advice."
)


# ---------------------------------------------------------------------------
# Helper Functions (S/R Detection, Live IV & Earnings Check)
# ---------------------------------------------------------------------------

def detect_support_resistance(
    close: pd.Series, window: int = 5, cluster_pct: float = 0.015
) -> Tuple[List[float], List[float]]:
    prices = close.values
    if len(prices) < window * 2 + 1:
        return [], []
    swing_levels: List[float] = []
    for i in range(window, len(prices) - window):
        seg = prices[i - window : i + window + 1]
        if prices[i] == seg.max() or prices[i] == seg.min():
            swing_levels.append(float(prices[i]))

    if not swing_levels:
        return [], []
    swing_levels.sort()
    clusters: List[List[float]] = [[swing_levels[0]]]
    for lvl in swing_levels[1:]:
        mean_val = float(np.mean(clusters[-1]))
        if abs(lvl - mean_val) / mean_val <= cluster_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])

    merged = [round(float(np.mean(c)), 2) for c in clusters]
    last_price = float(prices[-1])
    supports = sorted([lvl for lvl in merged if lvl < last_price], reverse=True)
    resistances = sorted([lvl for lvl in merged if lvl > last_price])
    return supports[:3], resistances[:3]


@st.cache_data(ttl=1800)
def fetch_options_context(sym: str, spot_price: float) -> Tuple[Optional[float], Optional[str], Optional[str]]:
    """
    Fetch nearest-expiry ATM straddle implied move (%) and upcoming earnings date
    via yfinance. Returns (implied_move_pct, expiry_str, earnings_warning).
    """
    implied_move_pct: Optional[float] = None
    expiry_str: Optional[str] = None
    earnings_warning: Optional[str] = None

    try:
        import yfinance as yf  # type: ignore

        tk = yf.Ticker(sym)

        # 1. Option-chain ATM straddle implied move
        expiries = tk.options
        if expiries:
            today = datetime.utcnow().date()
            valid_exps = [
                e for e in expiries
                if datetime.strptime(e, "%Y-%m-%d").date() >= today + timedelta(days=1)
            ]
            target_exp = valid_exps[0] if valid_exps else expiries[0]
            expiry_str = target_exp
            chain = tk.option_chain(target_exp)
            calls, puts = chain.calls, chain.puts
            if not calls.empty and not puts.empty and spot_price > 0:
                c_row = calls.iloc[(calls["strike"] - spot_price).abs().argsort()[:1]].iloc[0]
                p_row = puts.iloc[(puts["strike"] - spot_price).abs().argsort()[:1]].iloc[0]
                c_mid = (
                    float(c_row["bid"] + c_row["ask"]) / 2
                    if c_row.get("bid", 0) > 0 and c_row.get("ask", 0) > 0
                    else float(c_row["lastPrice"])
                )
                p_mid = (
                    float(p_row["bid"] + p_row["ask"]) / 2
                    if p_row.get("bid", 0) > 0 and p_row.get("ask", 0) > 0
                    else float(p_row["lastPrice"])
                )
                if c_mid > 0 and p_mid > 0:
                    implied_move_pct = ((c_mid + p_mid) / spot_price) * 100.0

        # 2. Earnings calendar check (within 7 days)
        cal = tk.calendar
        earn_date = None
        if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
            earn_date = pd.to_datetime(cal["Earnings Date"][0]).date()
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            earn_date = pd.to_datetime(cal.iloc[0, 0]).date()

        if earn_date is not None:
            days_until = (earn_date - datetime.utcnow().date()).days
            if 0 <= days_until <= 7:
                earnings_warning = f"⚠️ Earnings scheduled on **{earn_date}** ({days_until} days away) — widen strikes or skip selling!"
    except Exception:
        pass

    return implied_move_pct, expiry_str, earnings_warning


@st.cache_data(ttl=3600)
def load_and_analyze(sym: str, lookback: str):
    df, source_label = fetch_latest_data(ticker=sym, period=lookback)
    ind = compute_daily_indicators(df)
    weekly = score_weekly_trend(ind)
    stats = evaluate_bot(weekly)
    supports, resistances = detect_support_resistance(ind["Close"])
    return ind, weekly, stats, supports, resistances, source_label


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Primary Ticker", value="COST").strip().upper() or "COST"
    period = st.selectbox("Lookback Period", options=["1y", "2y", "5y"], index=1)

    margin_mode = st.radio(
        "Safety Margin Mode",
        options=["Standard (~85% OTM)", "Conservative (~90% OTM)"],
        index=0,
    )
    put_mult = 1.25 if "Standard" in margin_mode else 1.50
    call_mult = 1.35 if "Standard" in margin_mode else 1.60

    watchlist_raw = st.text_input(
        "Watchlist Scanner (comma-separated)",
        value="COST, SPY, QQQ, AAPL, MSFT, NVDA",
    )

    if st.button("🔄 Refresh Live Data"):
        st.cache_data.clear()


# ---------------------------------------------------------------------------
# Primary Ticker Analysis
# ---------------------------------------------------------------------------

ind, w, stats, supports, resistances, source_label = load_and_analyze(ticker, period)
row = w.iloc[-1]

score = int(row["Trend_Score"])
verdict = str(row["Verdict"])
close_price = float(row["Close"])
realized_move_pct = float(row["Exp_Move_1W"] * 100)

implied_move_pct, expiry_str, earnings_warning = fetch_options_context(ticker, close_price)
effective_move_pct = max(realized_move_pct, implied_move_pct or 0.0)

put_margin = -max(effective_move_pct * put_mult, 2.6)
call_margin = max(effective_move_pct * call_mult, 3.2)
put_strike = round(close_price * (1 + put_margin / 100.0), 2)
call_strike = round(close_price * (1 + call_margin / 100.0), 2)

st.info(f"**Data Source:** {source_label} | **Latest Weekly Bar:** {w.index[-1].date()}")
if earnings_warning:
    st.warning(earnings_warning)

if score >= 2:
    st.success(f"**Weekly Verdict:** {verdict} (Trend Score: {score:+d} / 5)")
elif score <= -2:
    st.error(f"**Weekly Verdict:** {verdict} (Trend Score: {score:+d} / 5)")
else:
    st.warning(f"**Weekly Verdict:** {verdict} (Trend Score: {score:+d} / 5)")

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{ticker} Close", f"${close_price:,.2f}")
c2.metric("Trend Score", f"{score:+d} / 5")
c3.metric("Put Safety Strike", f"${put_strike:,.2f}", f"{put_margin:.2f}% OTM")
c4.metric("Call Safety Strike", f"${call_strike:,.2f}", f"+{call_margin:.2f}% OTM")

iv_note = (
    f" | Live ATM Straddle Implied Move ({expiry_str}): **±{implied_move_pct:.2f}%**"
    if implied_move_pct is not None
    else ""
)
st.caption(f"20-Day Realized 1W Move: **±{realized_move_pct:.2f}%**{iv_note}")

# ---------------------------------------------------------------------------
# Chart with Support & Resistance Lines
# ---------------------------------------------------------------------------

plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(12, 7.4), gridspec_kw={"height_ratios": [2.3, 1.0]}, sharex=True
)
fig.patch.set_facecolor("#FFFFFF")

ax1.plot(ind.index, ind["Close"], color="#111827", linewidth=1.7, label=f"{ticker} Close")
ax1.plot(ind.index, ind["EMA21"], color="#f59e0b", linewidth=1.3, label="EMA 21")
ax1.plot(ind.index, ind["SMA50"], color="#7c3aed", linewidth=1.4, linestyle="--", label="SMA 50")

puts = w[w["Trend_Score"] >= 2]
calls = w[w["Trend_Score"] <= -2]
ax1.scatter(puts.index, puts["Close"], marker="^", color="#16a34a", s=55, zorder=5, label="UPTREND (Sell Put)")
ax1.scatter(calls.index, calls["Close"], marker="v", color="#dc2626", s=55, zorder=5, label="DOWNTREND (Sell Call)")

for idx, s in enumerate(supports, 1):
    ax1.axhline(s, color="#16a34a", linestyle=":", linewidth=1.2, alpha=0.75)
    ax1.text(ind.index[2], s, f" S{idx}: ${s:,.2f}", color="#15803d", fontsize=8, va="bottom", fontweight="bold")

for idx, r in enumerate(resistances, 1):
    ax1.axhline(r, color="#dc2626", linestyle=":", linewidth=1.2, alpha=0.75)
    ax1.text(ind.index[2], r, f" R{idx}: ${r:,.2f}", color="#b91c1c", fontsize=8, va="bottom", fontweight="bold")

ax1.set_title(f"{ticker} — {verdict} (Score: {score:+d}/5)", fontsize=12.5, fontweight="bold")
ax1.set_ylabel("Price ($)")
ax1.legend(loc="lower left", fontsize=8, frameon=True, ncol=2)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

bar_colors = [
    "#16a34a" if s >= 2 else ("#dc2626" if s <= -2 else "#94a3b8")
    for s in w["Trend_Score"]
]
ax2.bar(w.index, w["Trend_Score"], width=4.0, color=bar_colors, alpha=0.85)
ax2.axhline(2, color="#16a34a", linestyle="--", linewidth=1.0, alpha=0.7)
ax2.axhline(-2, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7)
ax2.axhline(0, color="#334155", linewidth=0.8)
ax2.set_ylim(-5.5, 5.5)
ax2.set_ylabel("Trend Score")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# ---------------------------------------------------------------------------
# Factor Breakdown, S/R Levels & Backtest Summary
# ---------------------------------------------------------------------------

col_left, col_mid, col_right = st.columns([1.2, 1.0, 1.2])

with col_left:
    st.subheader("5-Factor Breakdown")
    factors_df = pd.DataFrame(
        [
            {"Factor": "F1: Primary Trend (SMA50)", "Score": int(row["F1_Primary"])},
            {"Factor": "F2: Short-Term EMA (9/21)", "Score": int(row["F2_EMA"])},
            {"Factor": "F3: MACD Histogram", "Score": int(row["F3_MACD"])},
            {"Factor": "F4: RSI-14 Regime", "Score": int(row["F4_RSI"])},
            {"Factor": "F5: Weekly Bar Direction", "Score": int(row["F5_WeeklyBar"])},
        ]
    )
    st.dataframe(factors_df, use_container_width=True, hide_index=True)

with col_mid:
    st.subheader("Support & Resistance")
    sr_rows = [{"Type": f"Resistance R{i}", "Level": f"${r:,.2f}"} for i, r in enumerate(reversed(resistances), 1)]
    sr_rows.append({"Type": "Current Close", "Level": f"${close_price:,.2f}"})
    sr_rows.extend([{"Type": f"Support S{i}", "Level": f"${s:,.2f}"} for i, s in enumerate(supports, 1)])
    st.dataframe(pd.DataFrame(sr_rows), use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Historical OTM Backtest")
    b1, b2, b3 = st.columns(3)
    b1.metric("Combined Win%", f"{stats['overall_otm_win']:.1f}%")
    b2.metric("Sell Put Win%", f"{stats['put_otm_win']:.1f}%", f"{int(stats['put_weeks'])} wks")
    b3.metric("Sell Call Win%", f"{stats['call_otm_win']:.1f}%", f"{int(stats['call_weeks'])} wks")
    st.caption(f"Evaluated across {int(stats['total_weeks'])} weeks ({int(stats['skip_weeks'])} skipped).")

# ---------------------------------------------------------------------------
# Multi-Ticker Watchlist Scanner
# ---------------------------------------------------------------------------

st.subheader("🔍 Multi-Ticker Watchlist Scanner")
tickers = [t.strip().upper() for t in watchlist_raw.split(",") if t.strip()]
scan_rows = []
for sym in tickers[:12]:
    try:
        _, sym_w, sym_stats, _, _, _ = load_and_analyze(sym, period)
        r = sym_w.iloc[-1]
        sym_close = float(r["Close"])
        sym_vol = float(r["Exp_Move_1W"] * 100)
        p_m = -max(sym_vol * put_mult, 2.6)
        c_m = max(sym_vol * call_mult, 3.2)
        scan_rows.append(
            {
                "Ticker": sym,
                "Close ($)": round(sym_close, 2),
                "Score": int(r["Trend_Score"]),
                "Abs_Score": abs(int(r["Trend_Score"])),
                "Verdict": str(r["Verdict"]),
                "Put Strike ($)": round(sym_close * (1 + p_m / 100.0), 2),
                "Call Strike ($)": round(sym_close * (1 + c_m / 100.0), 2),
                "OTM Win%": round(sym_stats["overall_otm_win"], 1),
            }
        )
    except Exception:
        continue

if scan_rows:
    scan_df = (
        pd.DataFrame(scan_rows)
        .sort_values(by=["Abs_Score", "OTM Win%"], ascending=[False, False])
        .drop(columns=["Abs_Score"])
    )
    st.dataframe(scan_df, use_container_width=True, hide_index=True)

st.subheader(f"Recent Weekly Signals ({ticker})")
recent_cols = ["Close", "Trend_Score", "Verdict", "Put_Strike_Est", "Call_Strike_Est"]
recent_df = w[recent_cols].tail(12).iloc[::-1].copy()
recent_df.index = recent_df.index.strftime("%Y-%m-%d")
st.dataframe(recent_df.round(2), use_container_width=True)