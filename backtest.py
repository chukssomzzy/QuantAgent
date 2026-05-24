"""
Backtest QuantAgent's indicator-based strategy on the benchmark dataset.

Uses the same 5 technical indicators the Indicator Agent computes (RSI, MACD,
Stochastic, ROC, Williams %R), applies a majority-vote rule for LONG/SHORT,
and evaluates against the actual next-bar direction.

Metrics: accuracy, cumulative return, Sharpe ratio, Sortino ratio, max drawdown.
"""

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import talib


def load_window(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["Datetime"])
    return df


def indicator_signals(df: pd.DataFrame) -> dict:
    """Compute the 5 indicators and return individual LONG/SHORT votes."""
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values

    votes = {}

    # RSI
    rsi = talib.RSI(close, timeperiod=14)
    last_rsi = rsi[~np.isnan(rsi)][-1]
    if last_rsi < 30:
        votes["rsi"] = 1  # oversold -> LONG
    elif last_rsi > 70:
        votes["rsi"] = -1  # overbought -> SHORT
    else:
        votes["rsi"] = 1 if last_rsi > 50 else -1

    # MACD
    macd, macd_signal, macd_hist = talib.MACD(close, 12, 26, 9)
    valid = ~np.isnan(macd_hist)
    if valid.any():
        last_hist = macd_hist[valid][-1]
        prev_hist = macd_hist[valid][-2] if valid.sum() > 1 else 0
        votes["macd"] = 1 if last_hist > 0 or (last_hist > prev_hist) else -1
    else:
        votes["macd"] = 0

    # Stochastic
    stoch_k, stoch_d = talib.STOCH(high, low, close, 14, 3, 0, 3, 0)
    valid_k = stoch_k[~np.isnan(stoch_k)]
    valid_d = stoch_d[~np.isnan(stoch_d)]
    if len(valid_k) > 0 and len(valid_d) > 0:
        if valid_k[-1] < 20:
            votes["stoch"] = 1
        elif valid_k[-1] > 80:
            votes["stoch"] = -1
        else:
            votes["stoch"] = 1 if valid_k[-1] > valid_d[-1] else -1
    else:
        votes["stoch"] = 0

    # ROC
    roc = talib.ROC(close, timeperiod=10)
    valid_roc = roc[~np.isnan(roc)]
    if len(valid_roc) > 0:
        votes["roc"] = 1 if valid_roc[-1] > 0 else -1
    else:
        votes["roc"] = 0

    # Williams %R
    willr = talib.WILLR(high, low, close, timeperiod=14)
    valid_willr = willr[~np.isnan(willr)]
    if len(valid_willr) > 0:
        last_willr = valid_willr[-1]
        if last_willr < -80:
            votes["willr"] = 1  # oversold
        elif last_willr > -20:
            votes["willr"] = -1  # overbought
        else:
            votes["willr"] = 1 if last_willr > -50 else -1
    else:
        votes["willr"] = 0

    return votes


def run_backtest(benchmark_dir: str, timeframe: str = "4h"):
    """Run backtest across all assets and windows."""
    if timeframe == "4h":
        asset_dirs = [
            d for d in Path(benchmark_dir).iterdir()
            if d.is_dir() and d.name != "1h"
        ]
    else:
        base = Path(benchmark_dir) / "1h"
        asset_dirs = [d for d in base.iterdir() if d.is_dir()]

    all_results = {}

    for asset_dir in sorted(asset_dirs):
        asset = asset_dir.name.upper()
        csvs = sorted(glob.glob(str(asset_dir / "*.csv")))
        if not csvs:
            continue

        trades = []
        for csv_path in csvs:
            df = load_window(csv_path)
            if len(df) < 30:
                continue

            # Split: use all but last bar for analysis, last bar for outcome
            analysis_df = df.iloc[:-1].copy()
            next_bar = df.iloc[-1]
            prev_close = analysis_df.iloc[-1]["Close"]
            actual_return = (next_bar["Close"] - prev_close) / prev_close

            # Get indicator votes
            votes = indicator_signals(analysis_df)
            total_vote = sum(votes.values())
            signal = 1 if total_vote > 0 else -1  # LONG or SHORT

            # Signed return based on position
            trade_return = signal * actual_return
            correct = (signal == 1 and actual_return > 0) or (signal == -1 and actual_return < 0)

            trades.append({
                "file": os.path.basename(csv_path),
                "signal": "LONG" if signal == 1 else "SHORT",
                "actual_direction": "UP" if actual_return > 0 else "DOWN",
                "actual_return_pct": actual_return * 100,
                "trade_return_pct": trade_return * 100,
                "correct": correct,
                "votes": votes,
            })

        if not trades:
            continue

        # Compute metrics
        returns = np.array([t["trade_return_pct"] / 100 for t in trades])
        accuracy = np.mean([t["correct"] for t in trades]) * 100
        cum_return = np.prod(1 + returns) - 1
        mean_ret = np.mean(returns)

        # Sharpe (annualized, assuming bars_per_year based on timeframe)
        if timeframe == "4h":
            bars_per_year = 6 * 252  # ~6 bars/day * 252 trading days
        else:
            bars_per_year = 6.5 * 252  # ~6.5 hours/day * 252
        std_ret = np.std(returns, ddof=1) if len(returns) > 1 else 1e-9
        sharpe = (mean_ret / std_ret) * np.sqrt(bars_per_year) if std_ret > 0 else 0

        # Sortino
        downside = returns[returns < 0]
        downside_std = np.std(downside, ddof=1) if len(downside) > 1 else 1e-9
        sortino = (mean_ret / downside_std) * np.sqrt(bars_per_year) if downside_std > 0 else 0

        # Max drawdown
        equity = np.cumprod(1 + returns)
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak
        max_dd = drawdown.min() * 100

        # Win rate
        wins = sum(1 for r in returns if r > 0)
        win_rate = wins / len(returns) * 100

        all_results[asset] = {
            "n_trades": len(trades),
            "accuracy": accuracy,
            "cum_return_pct": cum_return * 100,
            "mean_return_pct": mean_ret * 100,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown_pct": max_dd,
            "win_rate": win_rate,
            "trades": trades,
        }

    return all_results


def print_results(results: dict, timeframe: str):
    print(f"\n{'='*90}")
    print(f"  QUANTAGENT INDICATOR BACKTEST — {timeframe.upper()} TIMEFRAME")
    print(f"{'='*90}")
    print(
        f"{'Asset':<8} {'Trades':>6} {'Acc%':>7} {'WinRate%':>8} "
        f"{'CumRet%':>9} {'Sharpe':>8} {'Sortino':>8} {'MaxDD%':>8}"
    )
    print("-" * 90)

    total_trades = 0
    all_acc = []
    all_sharpe = []
    all_cum = []

    for asset in sorted(results.keys()):
        r = results[asset]
        total_trades += r["n_trades"]
        all_acc.append(r["accuracy"])
        all_sharpe.append(r["sharpe"])
        all_cum.append(r["cum_return_pct"])
        print(
            f"{asset:<8} {r['n_trades']:>6} {r['accuracy']:>7.1f} {r['win_rate']:>8.1f} "
            f"{r['cum_return_pct']:>+9.2f} {r['sharpe']:>8.2f} {r['sortino']:>8.2f} {r['max_drawdown_pct']:>8.2f}"
        )

    print("-" * 90)
    print(
        f"{'AVG':<8} {total_trades:>6} {np.mean(all_acc):>7.1f} {'':>8} "
        f"{np.mean(all_cum):>+9.2f} {np.mean(all_sharpe):>8.2f}"
    )
    print(f"{'='*90}\n")


if __name__ == "__main__":
    benchmark_dir = os.path.join(os.path.dirname(__file__), "benchmark")

    print("Running 4h backtest...")
    results_4h = run_backtest(benchmark_dir, "4h")
    print_results(results_4h, "4h")

    print("Running 1h backtest...")
    results_1h = run_backtest(benchmark_dir, "1h")
    print_results(results_1h, "1h")
