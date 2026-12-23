"""Research only: paired exposure and re-entry policies on the same price path."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from quant_timing.book import simulate
from quant_timing.io import load_prices


def reentry(target: pd.Series, days: int, reset: pd.Series | None = None) -> pd.Series:
    """Cut immediately. After a cut, allow at most 1/days additional exposure each session."""
    if type(days) is not int or days < 1:
        raise ValueError("positive recovery length required")
    prior = 1.0
    values = []
    for i, level in enumerate(target):
        if reset is not None and reset.iloc[i]:
            prior = 1.0
        prior = min(float(level), prior + 1 / days)
        values.append(prior)
    return pd.Series(values, index=target.index)


def attribution(path, weight):
    # Link the difference to buy-and-hold by using strategy wealth before each
    # return and benchmark growth after it. No arithmetic summation of returns.
    net = path.net_return
    market = path.benchmark_return
    nav = (1 + net).cumprod()
    bench = (1 + market).cumprod()
    link = nav.shift(1, fill_value=1.0) * bench.iloc[-1] / bench
    gap = (weight - 1) * market
    table = pd.DataFrame(
        {
            "decision": path.decision_date,
            "weight": weight,
            "net": net,
            "benchmark": market,
            "avoided_loss": link * gap.clip(lower=0),
            "missed_gain": -link * gap.clip(upper=0),
            "fees": link * path.cost,
        }
    )
    avoided, missed, cost = table[["avoided_loss", "missed_gain", "fees"]].sum()
    if not np.isclose(avoided - missed - cost, nav.iloc[-1] - bench.iloc[-1], atol=1e-10, rtol=0):
        raise ArithmeticError("paired return attribution did not reconcile")
    summary = dict(
        net=nav.iloc[-1] - 1,
        benchmark=bench.iloc[-1] - 1,
        drawdown=(nav / nav.cummax().clip(lower=1) - 1).min(),
        annual_vol=net.std() * np.sqrt(252),
        turnover=path.turnover.sum(),
        exposure=weight.mean(),
        avoided_loss=avoided,
        missed_gain=missed,
        fees=cost,
    )
    return table, summary


def compare(prices, market, states, *, train=500, gap=20, window=120, bps=10.0, lag=0):
    if (
        not prices.index.equals(states.index)
        or not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
    ):
        raise ValueError("unaligned prices and states")
    if not states.market.eq(market).all() or states.index.hasnans:
        raise ValueError("market mismatch")
    if not states.schema.eq("quant-regime/daily-v1").all():
        raise ValueError("unsupported state schema")
    for key in ("observation_at", "available_at"):
        if not pd.DatetimeIndex(pd.to_datetime(states[key])).equals(prices.index):
            raise ValueError("only same-session states supported")
    if lag not in (0, 1) or not np.isfinite(bps) or bps < 0 or train < 2 or gap < 0 or window < 1:
        raise ValueError("invalid protocol")
    start = train + gap
    stop = start + ((len(prices) - 1 - start) // window) * window
    if stop <= start:
        raise ValueError("insufficient test history")
    raw = states.regime.map({"high_vol": 0.5, "risk_on": 1.0, "risk_off": 0.3, "warmup": 0.0})
    valid = states.regime.ne("warmup")
    if raw.isna().any() or not valid.iloc[train - 1 :].all():
        raise ValueError("unknown state or inadequate warmup")
    fixed = raw.iloc[:train].loc[valid.iloc[:train]].mean()
    # No dates from events.csv are used. Phases are observed through today's close.
    stress = states.phase.isin(["selloff", "drawdown"])
    cut = pd.Series(np.where(stress, 0.3, 1.0), index=prices.index)
    rebound = states.phase.eq("rebound")
    vol = prices[market].pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
    weights = {
        "full": raw * 0 + 1,
        "fixed": raw * 0 + fixed,
        "legacy": raw,
        "vol15": (0.15 / vol).clip(upper=1.0).fillna(0.0),
        "stress_fast": cut,
        "stress_5": reentry(cut, 5),
        "stress_10": reentry(cut, 10),
        "rebound": reentry(cut, 10, reset=rebound),
    }
    summaries, details, folds = [], [], []
    for strategy, w in weights.items():
        w = w.shift(lag, fill_value=0.0)
        book = pd.DataFrame({market: w, "CASH": 1 - w})
        path = simulate(book, book, prices[[market]], market, bps).iloc[start + 1 : stop + 1]
        earned = w.shift().reindex(path.index)
        daily, metrics = attribution(path, earned)
        daily["strategy"] = strategy
        details.append(daily)
        summaries.append(dict(strategy=strategy, **metrics))
        for i in range(0, len(path), window):
            part = path.iloc[i : i + window]
            _, m = attribution(part, earned.reindex(part.index))
            folds.append(dict(strategy=strategy, fold=i // window + 1, **m))
    return pd.DataFrame(summaries), pd.concat(details), pd.DataFrame(folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--market", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prices = load_prices(args.prices)
    states = pd.read_csv(args.states, parse_dates=["date"], index_col="date")
    results = [
        compare(prices, args.market, states, bps=fee, lag=lag)
        for fee, lag in [(10, 0), (10, 1), (20, 0)]
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    for label, frames in zip(("base", "delayed", "double"), results, strict=True):
        for name, frame in zip(("summary", "daily", "folds"), frames, strict=True):
            frame.to_csv(args.out / f"{label}-{name}.csv", index=name == "daily")


if __name__ == "__main__":
    main()
