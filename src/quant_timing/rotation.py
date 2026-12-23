"""Frozen weekly rotation experiment. Decision at t, fill at t+1 close, hold for 5 returns."""

import numpy as np
import pandas as pd


def backtest(prices, states, *, start="2025-01-01", stride=5, offset=0, bps=10.0, delay=1):
    if (
        not prices.index.equals(states.index)
        or not prices.index.is_monotonic_increasing
        or not prices.index.is_unique
    ):
        raise ValueError("need aligned, ordered sessions")
    if (
        stride < 1
        or delay < 1
        or not 0 <= offset < stride
        or bps < 0
        or not np.isfinite(prices.to_numpy()).all()
        or prices.le(0).any().any()
    ):
        raise ValueError("invalid prices or execution convention")
    idx = prices.index
    initial = idx.searchsorted(start) + offset
    px = prices.to_numpy()
    history = []
    records = []
    n = px.shape[1]
    for i in range(
        initial - (max(0, initial - 80) // stride) * stride, len(px) - stride - delay, stride
    ):
        entry = i + delay
        last = entry + stride
        state = states.iloc[i]
        if pd.isna(state) or state == "warmup":
            continue
        if i >= initial:
            observed = [h for h in history if h[0] < i]
            if len(observed) < 12:
                raise ValueError("insufficient history")
            same = [r for _, s, r in observed if s == state]
            unconditional = np.mean([r for _, _, r in observed], axis=0)
            score = (np.sum(same, axis=0) + 20 * unconditional) / (len(same) + 20)
            ranks = {
                "equal": np.ones(n) / n,
                "momentum": px[i] / px[i - 60] - 1,
                "unconditional": unconditional,
                "state": score,
            }
            for name, scores in ranks.items():
                top = 1 if n == 2 else 2
                chosen = np.argsort(-scores, kind="stable")[:top]
                w = np.zeros(n)
                w[chosen] = 1 / top
                if name == "equal":
                    w[:] = 1 / n
                records.append(
                    {
                        "decision": idx[i],
                        "entry": idx[entry],
                        "exit": idx[last],
                        "regime": state,
                        "strategy": name,
                        "trained_until": idx[observed[-1][0]],
                        "prior_same": len(same),
                        "weights": w,
                        "relative": px[last] / px[entry],
                    }
                )
        history.append((last, state, px[last] / px[entry] - 1))
    rows = []
    for strategy, g in pd.DataFrame(records).groupby("strategy"):
        drift = np.zeros(n)
        for data in g.to_dict("records"):
            w = data.pop("weights")
            rel = data.pop("relative")
            buys = np.maximum(w - drift, 0).sum()
            sells = np.maximum(drift - w, 0).sum()
            turnover = buys + sells
            gross = w @ rel
            drift = w * rel / gross
            rows.append(
                dict(
                    **data,
                    names="|".join(prices.columns[w > 0]),
                    turnover=turnover,
                    gross=gross - 1,
                    net=gross * (1 - turnover * bps / 10000) - 1,
                )
            )
    table = pd.DataFrame(rows)
    if not (table.trained_until < table.decision).all():
        raise ArithmeticError("lookahead")
    return table


def summarize(table):
    results = []
    for key, g in table.groupby("strategy"):
        nav = (1 + g.net).cumprod()
        results.append(
            {
                "strategy": key,
                "periods": len(g),
                "start": g.entry.iloc[0],
                "end": g.exit.iloc[-1],
                "net": nav.iloc[-1] - 1,
                "drawdown": (nav / nav.cummax().clip(lower=1) - 1).min(),
                "traded": g.turnover.sum(),
            }
        )
    return pd.DataFrame(results)
