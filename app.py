"""
Streamlit Web Dashboard for Weekly Trend Judge Bot
==================================================
Deploy on Streamlit Community Cloud (share.streamlit.io) with:
- weekly_trend_judge_bot.py
- app.py
- requirements.txt
"""

from __future__ import annotations

import matplotlib.pyplot as plt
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
    "5-Factor weekly trend scoring (-5 to +5) with volatility-adjusted OTM safety strikes "
    "for weekly Put/Call credit sellers. Educational & technical analysis only—not financial advice."
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker Symbol", value="COST").strip().upper() or "COST"
    period = st.selectbox("Lookback Period", options=["1y", "2y", "5y"], index=1)
    if st.button("🔄 Refresh Live Data"):
        st.cache_data.clear()


@st.cache_data(ttl=3600)
def load_and_analyze(sym: str, lookback: str):
    df, source_label = fetch_latest_data(ticker=sym, period=lookback)
    ind = compute_daily_indicators(df)
    weekly = score_weekly_trend(ind)
    stats = evaluate_bot(weekly)
    return ind, weekly, stats, source_label


ind, w, stats, source_label = load_and_analyze(ticker, period)
row = w.iloc[-1]

score = int(row["Trend_Score"])
verdict = str(row["Verdict"])
close_price = float(row["Close"])
exp_move = float(row["Exp_Move_1W"] * 100)
put_strike = float(row["Put_Strike_Est"])
call_strike = float(row["Call_Strike_Est"])
put_margin = float(row["Put_Margin_Pct"] * 100)
call_margin = float(row["Call_Margin_Pct"] * 100)

st.info(f"**Data Source:** {source_label} | **Latest Weekly Bar:** {w.index[-1].date()}")

# ---------------------------------------------------------------------------
# Top Verdict & Safety Strike Metrics
# ---------------------------------------------------------------------------

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(f"{ticker} Close", f"${close_price:,.2f}")
c2.metric("Trend Score", f"{score:+d} / 5")
c3.metric("Weekly Verdict", verdict)
c4.metric("Put Safety Strike", f"${put_strike:,.2f}", f"{put_margin:.2f}% OTM")
c5.metric("Call Safety Strike", f"${call_strike:,.2f}", f"+{call_margin:.2f}% OTM")

st.caption(f"Estimated 1-Week Expected Move (1-SD): **±{exp_move:.2f}%**")

# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True
)
fig.patch.set_facecolor("#FFFFFF")

ax1.plot(ind.index, ind["Close"], color="#111827", linewidth=1.7, label=f"{ticker} Daily Close")
ax1.plot(ind.index, ind["EMA21"], color="#f59e0b", linewidth=1.3, label="EMA 21")
ax1.plot(ind.index, ind["SMA50"], color="#7c3aed", linewidth=1.4, linestyle="--", label="SMA 50")

puts = w[w["Trend_Score"] >= 2]
calls = w[w["Trend_Score"] <= -2]
ax1.scatter(puts.index, puts["Close"], marker="^", color="#16a34a", s=55, zorder=5, label="UPTREND (Sell Put)")
ax1.scatter(calls.index, calls["Close"], marker="v", color="#dc2626", s=55, zorder=5, label="DOWNTREND (Sell Call)")

ax1.set_title(f"{ticker} — {verdict} (Score: {score:+d}/5)", fontsize=12.5, fontweight="bold")
ax1.set_ylabel("Price ($)")
ax1.legend(loc="lower left", fontsize=8.5, frameon=True, ncol=2)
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
# Factor Breakdown & Backtest Summary
# ---------------------------------------------------------------------------

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("5-Factor Breakdown (Latest Week)")
    factors_df = pd.DataFrame(
        [
            {"Factor": "F1: Primary Trend (Close vs SMA50)", "Score": int(row["F1_Primary"])},
            {"Factor": "F2: Short-Term EMA (EMA9 & EMA21)", "Score": int(row["F2_EMA"])},
            {"Factor": "F3: MACD Histogram Momentum", "Score": int(row["F3_MACD"])},
            {"Factor": "F4: RSI-14 Regime", "Score": int(row["F4_RSI"])},
            {"Factor": "F5: Weekly Bar Direction", "Score": int(row["F5_WeeklyBar"])},
        ]
    )
    st.dataframe(factors_df, use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Historical OTM Backtest")
    b1, b2, b3 = st.columns(3)
    b1.metric("Combined OTM Win%", f"{stats['overall_otm_win']:.1f}%")
    b2.metric("Sell Put OTM Win%", f"{stats['put_otm_win']:.1f}%", f"{int(stats['put_weeks'])} wks")
    b3.metric("Sell Call OTM Win%", f"{stats['call_otm_win']:.1f}%", f"{int(stats['call_weeks'])} wks")
    st.caption(
        f"Evaluated across {int(stats['total_weeks'])} weeks "
        f"({int(stats['skip_weeks'])} mixed weeks skipped)."
    )

st.subheader("Recent Weekly Signals")
recent_cols = [
    "Close", "Trend_Score", "Verdict", "Put_Strike_Est", "Call_Strike_Est"
]
recent_df = w[recent_cols].tail(12).iloc[::-1].copy()
recent_df.index = recent_df.index.strftime("%Y-%m-%d")
st.dataframe(recent_df.round(2), use_container_width=True)