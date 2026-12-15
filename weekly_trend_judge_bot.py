"""
Weekly Trend Judge Bot (Auto-Updating, Uptrend vs. Downtrend for Options Sellers)
=================================================================================
Judges whether a stock is entering an UPTREND, DOWNTREND, or SIDEWAYS/MIXED
regime for the upcoming week using a transparent 5-Factor Chart Score (-5 to +5),
and translates the verdict into:
- SELL PUT (with -1.25x 1-week vol / Support-anchored strike)
- SELL CALL (with +1.35x 1-week vol / Resistance-anchored strike)
- SKIP / IRON CONDOR (when trend & momentum conflict)

Data Priority:
1. Local CSV if `--csv <path>` is passed
2. Live auto-update via `yfinance` (`pip install yfinance`)
3. Embedded COST history fallback (Mar 2, 2026 - Dec 11, 2026) if offline

Usage:
    python3 weekly_trend_judge_bot.py
    python3 weekly_trend_judge_bot.py --ticker COST --period 2y
    python3 weekly_trend_judge_bot.py --save-csv cost_history.csv --no-plot
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Embedded COST Daily Closing Prices Fallback (Mar 2, 2026 - Dec 11, 2026)
# ---------------------------------------------------------------------------

COST_HISTORY: List[Tuple[str, float]] = [
    ("2026-03-02", 970.975), ("2026-03-03", 975.817), ("2026-03-04", 974.819),
    ("2026-03-05", 951.416), ("2026-03-06", 966.453), ("2026-03-09", 973.425),
    ("2026-03-10", 965.737), ("2026-03-11", 960.769), ("2026-03-12", 971.508),
    ("2026-03-13", 976.456), ("2026-03-16", 969.978), ("2026-03-17", 964.575),
    ("2026-03-18", 948.850), ("2026-03-19", 943.873), ("2026-03-20", 941.500),
    ("2026-03-23", 935.110), ("2026-03-24", 942.943), ("2026-03-25", 943.950),
    ("2026-03-26", 948.588), ("2026-03-27", 952.665), ("2026-03-30", 964.982),
    ("2026-03-31", 964.836), ("2026-04-01", 964.962), ("2026-04-02", 982.779),
    ("2026-04-06", 986.255), ("2026-04-07", 981.084), ("2026-04-08", 997.603),
    ("2026-04-09", 999.308), ("2026-04-10", 966.812), ("2026-04-13", 949.750),
    ("2026-04-14", 943.892), ("2026-04-15", 953.527), ("2026-04-16", 955.909),
    ("2026-04-17", 968.187), ("2026-04-20", 966.202), ("2026-04-21", 973.919),
    ("2026-04-22", 971.876), ("2026-04-23", 982.217), ("2026-04-24", 979.090),
    ("2026-04-27", 966.366), ("2026-04-28", 962.483), ("2026-04-29", 967.005),
    ("2026-04-30", 982.362), ("2026-05-01", 981.044), ("2026-05-04", 982.101),
    ("2026-05-05", 985.621), ("2026-05-06", 965.577), ("2026-05-07", 981.393),
    ("2026-05-08", 978.222), ("2026-05-11", 969.184), ("2026-05-12", 990.915),
    ("2026-05-13", 1001.780), ("2026-05-14", 1009.700), ("2026-05-15", 1017.160),
    ("2026-05-18", 1043.850), ("2026-05-19", 1061.160), ("2026-05-20", 1041.470),
    ("2026-05-21", 1018.620), ("2026-05-22", 997.083), ("2026-05-26", 972.539),
    ("2026-05-27", 973.276), ("2026-05-28", 965.044), ("2026-05-29", 927.342),
    ("2026-06-01", 917.441), ("2026-06-02", 925.354), ("2026-06-03", 932.685),
    ("2026-06-04", 942.886), ("2026-06-05", 942.421), ("2026-06-08", 945.213),
    ("2026-06-09", 939.240), ("2026-06-10", 953.572), ("2026-06-11", 946.125),
    ("2026-06-12", 952.583), ("2026-06-15", 949.771), ("2026-06-16", 956.782),
    ("2026-06-17", 936.331), ("2026-06-18", 922.619), ("2026-06-22", 922.522),
    ("2026-06-23", 928.661), ("2026-06-24", 931.967), ("2026-06-25", 913.688),
    ("2026-06-26", 923.676), ("2026-06-29", 917.994), ("2026-06-30", 907.124),
    ("2026-07-01", 896.651), ("2026-07-02", 922.833), ("2026-07-06", 921.456),
    ("2026-07-07", 918.789), ("2026-07-08", 924.248), ("2026-07-09", 885.305),
    ("2026-07-10", 888.486), ("2026-07-13", 898.357), ("2026-07-14", 893.819),
    ("2026-07-15", 888.767), ("2026-07-16", 916.917), ("2026-07-17", 912.360),
    ("2026-07-20", 907.444), ("2026-07-21", 901.063), ("2026-07-22", 899.211),
    ("2026-07-23", 897.999), ("2026-07-24", 908.138), ("2026-07-27", 924.213),
    ("2026-07-28", 938.781), ("2026-07-29", 946.017), ("2026-07-30", 926.728),
    ("2026-07-31", 924.513), ("2026-08-03", 926.641), ("2026-08-04", 920.590),
    ("2026-08-05", 914.898), ("2026-08-06", 921.852), ("2026-08-07", 920.561),
    ("2026-08-10", 925.349), ("2026-08-11", 917.161), ("2026-08-12", 922.265),
    ("2026-08-13", 934.187), ("2026-08-14", 933.459), ("2026-08-17", 926.077),
    ("2026-08-18", 933.701), ("2026-08-19", 929.467), ("2026-08-20", 906.662),
    ("2026-08-21", 920.483), ("2026-08-24", 943.462), ("2026-08-25", 932.400),
    ("2026-08-26", 928.622), ("2026-08-27", 907.779), ("2026-08-28", 918.278),
    ("2026-08-31", 916.744), ("2026-09-01", 912.927), ("2026-09-02", 901.777),
    ("2026-09-03", 898.795), ("2026-09-04", 889.403), ("2026-09-08", 884.003),
    ("2026-09-09", 876.641), ("2026-09-10", 876.427), ("2026-09-11", 878.749),
    ("2026-09-14", 892.482), ("2026-09-15", 875.427), ("2026-09-16", 868.036),
    ("2026-09-17", 868.221), ("2026-09-18", 869.561), ("2026-09-21", 872.640),
    ("2026-09-22", 873.543), ("2026-09-23", 878.681), ("2026-09-24", 870.697),
    ("2026-09-25", 896.226), ("2026-09-28", 896.377), ("2026-09-29", 897.999),
    ("2026-09-30", 884.159), ("2026-10-01", 888.626), ("2026-10-02", 894.172),
    ("2026-10-05", 896.959), ("2026-10-06", 908.770), ("2026-10-07", 915.151),
    ("2026-10-08", 920.658), ("2026-10-09", 919.687), ("2026-10-12", 931.846),
    ("2026-10-13", 927.175), ("2026-10-14", 953.758), ("2026-10-15", 949.882),
    ("2026-10-16", 960.663), ("2026-10-19", 966.898), ("2026-10-20", 966.005),
    ("2026-10-21", 969.599), ("2026-10-22", 988.926), ("2026-10-23", 974.464),
    ("2026-10-26", 976.252), ("2026-10-27", 963.596), ("2026-10-28", 954.467),
    ("2026-10-29", 967.433), ("2026-10-30", 984.620), ("2026-11-02", 1012.120),
    ("2026-11-03", 991.409), ("2026-11-04", 1017.880), ("2026-11-05", 1036.470),
    ("2026-11-06", 1024.770), ("2026-11-09", 1037.050), ("2026-11-10", 1037.010),
    ("2026-11-11", 1057.890), ("2026-11-12", 1062.370), ("2026-11-13", 1075.980),
    ("2026-11-16", 1083.310), ("2026-11-17", 1079.750), ("2026-11-18", 1066.660),
    ("2026-11-19", 1063.940), ("2026-11-20", 1072.030), ("2026-11-23", 1067.910),
    ("2026-11-24", 1091.710), ("2026-11-25", 1086.810), ("2026-11-27", 1097.810),
    ("2026-11-30", 1079.730), ("2026-12-01", 1077.060), ("2026-12-02", 1090.290),
    ("2026-12-03", 1095.260), ("2026-12-04", 1105.040), ("2026-12-07", 1096.730),
    ("2026-12-08", 1085.860), ("2026-12-09", 1081.250), ("2026-12-10", 1066.320),
    ("2026-12-11", 1048.880),
]


def load_embedded_costco() -> pd.DataFrame:
    df = pd.DataFrame(COST_HISTORY, columns=["Date", "Close"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()


def load_csv(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, parse_dates=["Date"], index_col="Date")
    if "Close" not in df.columns:
        raise ValueError("CSV must contain a 'Close' column.")
    return df[["Close"]].dropna().sort_index()


def fetch_latest_data(
    ticker: str = "COST",
    period: str = "2y",
    csv_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Auto-fetch latest daily closing prices via yfinance, with CSV and embedded fallback.
    Returns (DataFrame, source_label).
    """
    if csv_path:
        return load_csv(csv_path), f"CSV ({csv_path})"

    try:
        import yfinance as yf  # type: ignore

        raw = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
        if raw is not None and not raw.empty:
            # Handle MultiIndex columns returned by newer yfinance versions
            if isinstance(raw.columns, pd.MultiIndex):
                close_col = raw["Close"]
                if isinstance(close_col, pd.DataFrame):
                    close_series = close_col.iloc[:, 0]
                else:
                    close_series = close_col
            else:
                close_series = raw["Close"]

            df = pd.DataFrame({"Close": close_series}).dropna()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "Date"
            if len(df) >= 60:
                return df.sort_index(), f"yfinance live ({ticker}, {period})"
    except Exception as exc:
        print(f"[Info] Live fetch unavailable ({exc}); using embedded fallback.")

    return load_embedded_costco(), "Embedded COST history (offline fallback)"


# ---------------------------------------------------------------------------
# 5-Factor Weekly Trend Judge
# ---------------------------------------------------------------------------

def compute_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]

    out["EMA9"] = close.ewm(span=9, adjust=False).mean()
    out["EMA21"] = close.ewm(span=21, adjust=False).mean()
    out["SMA50"] = close.rolling(50).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD_Hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    out["Vol_20d"] = close.pct_change().rolling(20).std() * np.sqrt(252)
    return out


def score_weekly_trend(ind: pd.DataFrame) -> pd.DataFrame:
    """
    Resample to Friday weekly bars and compute the 5-Factor Trend Score (-5 to +5):
      F1: Primary Trend       (Close > SMA50 => +1, else -1)
      F2: Short-Term EMA      (Close > EMA21 & EMA9 > EMA21 => +1; both below => -1; else 0)
      F3: MACD Momentum       (MACD_Hist > 0 => +1, else -1)
      F4: RSI Regime          (50 < RSI14 < 70 => +1; 30 < RSI14 < 50 => -1; else 0)
      F5: Weekly Price Action (This week's close > last week's close => +1, else -1)
    """
    w = ind.resample("W-FRI").last().dropna(subset=["SMA50", "RSI14"]).copy()
    w["Prev_Close"] = w["Close"].shift(1)

    w["F1_Primary"] = np.where(w["Close"] > w["SMA50"], 1, -1)
    w["F2_EMA"] = np.where(
        (w["Close"] > w["EMA21"]) & (w["EMA9"] > w["EMA21"]),
        1,
        np.where((w["Close"] < w["EMA21"]) & (w["EMA9"] < w["EMA21"]), -1, 0),
    )
    w["F3_MACD"] = np.where(w["MACD_Hist"] > 0, 1, -1)
    w["F4_RSI"] = np.where(
        (w["RSI14"] > 50) & (w["RSI14"] < 70),
        1,
        np.where((w["RSI14"] < 50) & (w["RSI14"] > 30), -1, 0),
    )
    w["F5_WeeklyBar"] = np.where(w["Close"] > w["Prev_Close"], 1, -1)
    w.loc[w["Prev_Close"].isna(), "F5_WeeklyBar"] = 0

    w["Trend_Score"] = (
        w["F1_Primary"] + w["F2_EMA"] + w["F3_MACD"] + w["F4_RSI"] + w["F5_WeeklyBar"]
    )

    w["Verdict"] = np.where(
        w["Trend_Score"] >= 2,
        "UPTREND -> SELL PUT",
        np.where(
            w["Trend_Score"] <= -2,
            "DOWNTREND -> SELL CALL",
            "MIXED -> SKIP / IRON CONDOR",
        ),
    )

    # 1-Week Expected Move = Vol_20d * sqrt(5/252)
    w["Exp_Move_1W"] = w["Vol_20d"] * np.sqrt(5 / 252)
    w["Put_Margin_Pct"] = -(w["Exp_Move_1W"] * 1.25).clip(lower=0.026)
    w["Call_Margin_Pct"] = (w["Exp_Move_1W"] * 1.35).clip(lower=0.032)
    w["Put_Strike_Est"] = (w["Close"] * (1 + w["Put_Margin_Pct"])).round(2)
    w["Call_Strike_Est"] = (w["Close"] * (1 + w["Call_Margin_Pct"])).round(2)

    w["Next_W_Ret"] = w["Close"].shift(-1) / w["Close"] - 1.0
    return w


@dataclass
class TrendVerdict:
    date: pd.Timestamp
    close: float
    score: int
    verdict: str
    factors: Dict[str, int]
    exp_move_pct: float
    put_strike: float
    call_strike: float
    put_margin_pct: float
    call_margin_pct: float


def evaluate_bot(w: pd.DataFrame) -> Dict[str, float]:
    eval_w = w.dropna(subset=["Next_W_Ret"]).copy()
    puts = eval_w[eval_w["Trend_Score"] >= 2]
    calls = eval_w[eval_w["Trend_Score"] <= -2]
    skips = eval_w[eval_w["Trend_Score"].between(-1, 1)]

    put_dir_acc = (puts["Next_W_Ret"] > 0).mean() * 100 if len(puts) else 0.0
    put_otm_win = (puts["Next_W_Ret"] > puts["Put_Margin_Pct"]).mean() * 100 if len(puts) else 0.0

    call_dir_acc = (calls["Next_W_Ret"] < 0).mean() * 100 if len(calls) else 0.0
    call_otm_win = (calls["Next_W_Ret"] < calls["Call_Margin_Pct"]).mean() * 100 if len(calls) else 0.0

    total_trades = len(puts) + len(calls)
    total_otm_wins = (
        int((puts["Next_W_Ret"] > puts["Put_Margin_Pct"]).sum())
        + int((calls["Next_W_Ret"] < calls["Call_Margin_Pct"]).sum())
    )
    overall_otm_win = (total_otm_wins / total_trades) * 100 if total_trades else 0.0

    return {
        "total_weeks": len(eval_w),
        "put_weeks": len(puts),
        "put_dir_acc": put_dir_acc,
        "put_otm_win": put_otm_win,
        "call_weeks": len(calls),
        "call_dir_acc": call_dir_acc,
        "call_otm_win": call_otm_win,
        "skip_weeks": len(skips),
        "overall_otm_win": overall_otm_win,
    }


def plot_trend_judge(
    ind: pd.DataFrame, w: pd.DataFrame, latest: TrendVerdict, ticker: str, output_path: str
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.8), gridspec_kw={"height_ratios": [2.2, 1.1]}, sharex=True
    )
    fig.patch.set_facecolor("#FFFFFF")

    ax1.plot(ind.index, ind["Close"], color="#111827", linewidth=1.7, label=f"{ticker} Daily Close")
    ax1.plot(ind.index, ind["EMA21"], color="#f59e0b", linewidth=1.3, label="EMA 21")
    ax1.plot(ind.index, ind["SMA50"], color="#7c3aed", linewidth=1.4, linestyle="--", label="SMA 50")

    puts = w[w["Trend_Score"] >= 2]
    calls = w[w["Trend_Score"] <= -2]
    ax1.scatter(puts.index, puts["Close"], marker="^", color="#16a34a", s=55, zorder=5, label="Weekly: UPTREND (Sell Put)")
    ax1.scatter(calls.index, calls["Close"], marker="v", color="#dc2626", s=55, zorder=5, label="Weekly: DOWNTREND (Sell Call)")

    ax1.set_title(
        f"{ticker} Weekly Trend Judge — Verdict: {latest.verdict} (Score: {latest.score:+d}/5)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Price ($)", fontsize=10)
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
    ax2.set_ylabel("Trend Score (-5 to +5)", fontsize=10)
    ax2.set_title("5-Factor Weekly Trend Score (>= +2: Sell Put | <= -2: Sell Call | -1..+1: Skip)", fontsize=10, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-Updating Weekly Trend Judge Bot")
    parser.add_argument("--ticker", default="COST", help="Stock ticker symbol (default: COST)")
    parser.add_argument("--period", default="2y", help="yfinance lookback period (default: 2y)")
    parser.add_argument("--csv", default=None, help="Optional path to local CSV (Date, Close)")
    parser.add_argument("--save-csv", default=None, help="Optional path to save fetched prices as CSV")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating the PNG chart")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, source_label = fetch_latest_data(ticker=args.ticker, period=args.period, csv_path=args.csv)
    if args.save_csv:
        df.to_csv(args.save_csv)
        print(f"Saved price cache to: {args.save_csv}")

    ind = compute_daily_indicators(df)
    w = score_weekly_trend(ind)
    stats = evaluate_bot(w)

    row = w.iloc[-1]
    latest = TrendVerdict(
        date=w.index[-1],
        close=float(row["Close"]),
        score=int(row["Trend_Score"]),
        verdict=str(row["Verdict"]),
        factors={
            "F1_Primary(SMA50)": int(row["F1_Primary"]),
            "F2_EMA(9/21)": int(row["F2_EMA"]),
            "F3_MACD_Hist": int(row["F3_MACD"]),
            "F4_RSI14": int(row["F4_RSI"]),
            "F5_WeeklyBar": int(row["F5_WeeklyBar"]),
        },
        exp_move_pct=float(row["Exp_Move_1W"] * 100),
        put_strike=float(row["Put_Strike_Est"]),
        call_strike=float(row["Call_Strike_Est"]),
        put_margin_pct=float(row["Put_Margin_Pct"] * 100),
        call_margin_pct=float(row["Call_Margin_Pct"] * 100),
    )

    print(f"\n=== {args.ticker} Weekly Trend Judge Verdict (As of {latest.date.date()}) ===")
    print(f"Data Source:          {source_label}")
    print(f"Close:                ${latest.close:,.2f}")
    print(f"5-Factor Trend Score: {latest.score:+d} / 5")
    print(f"Factor Breakdown:     {latest.factors}")
    print(f"Verdict:              {latest.verdict}")
    print(f"1-Week Expected Move: +/-{latest.exp_move_pct:.2f}%")
    print(f"Put Safety Strike:    ${latest.put_strike:,.2f} ({latest.put_margin_pct:.2f}% OTM)")
    print(f"Call Safety Strike:   ${latest.call_strike:,.2f} (+{latest.call_margin_pct:.2f}% OTM)")

    print("\n=== Backtest Across Evaluated Weeks ===")
    print(f"Total Weeks:          {stats['total_weeks']} (Put: {stats['put_weeks']}, Call: {stats['call_weeks']}, Skip: {stats['skip_weeks']})")
    print(f"Sell Put OTM Win%:    {stats['put_otm_win']:.1f}% (Exact Up%: {stats['put_dir_acc']:.1f}%)")
    print(f"Sell Call OTM Win%:   {stats['call_otm_win']:.1f}% (Exact Down%: {stats['call_dir_acc']:.1f}%)")
    print(f"Combined OTM Win%:    {stats['overall_otm_win']:.1f}%")

    if not args.no_plot:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        chart_path = os.path.join(script_dir, "weekly_trend_judge_chart.png")
        plot_trend_judge(ind, w, latest, args.ticker, chart_path)
        print(f"Saved chart to: {chart_path}")


if __name__ == "__main__":
    main()