"""Additional matched-exposure diagnostics. Matched weights are ex post only."""

import numpy as np
import pandas as pd

from quant_timing.book import simulate
from quant_timing.recovery import attribution


def compare_exposure(source, out, dest):
    prices = pd.read_csv(source, index_col="date", parse_dates=True)
    rows, phases = [], []

    def sharpe(r):
        return np.sqrt(252) * r.mean() / r.std()

    for m in ["hs300", "csi500", "csi1000"]:
        d = out / m
        daily = pd.read_csv(
            d / "attribution.csv", index_col="date", parse_dates=["date", "decision"]
        )
        dates = daily.loc[daily.strategy.eq("full")].index
        state = pd.read_csv(d / "states.csv", index_col="date", parse_dates=True)
        price = prices[[m]]

        def simulate_weight(weight, m=m, price=price, dates=dates):
            w = pd.DataFrame({m: weight, "CASH": 1 - weight}, index=price.index)
            path = simulate(w, w, price, m, 10).loc[dates]
            return attribution(path, w[m].shift().loc[dates])

        high = pd.Series(np.where(state.regime.eq("high_vol"), 0.5, 1.0), index=state.index)
        hv, _ = simulate_weight(high)
        daily = pd.concat([daily, hv.assign(strategy="high_only")])
        market_dd = simulate_weight(1.0)[1]["drawdown"]
        for strategy, part in daily.groupby("strategy"):
            avg = part.weight.mean()
            control, c = simulate_weight(avg)
            nav = (1 + part.net).cumprod()
            dd = (nav / nav.cummax().clip(lower=1) - 1).min()
            assert np.allclose(part.benchmark, control.benchmark)
            rows.append(
                {
                    "market": m,
                    "strategy": strategy,
                    "weight": avg,
                    "net": nav.iloc[-1] - 1,
                    "matched_net": c["net"],
                    "sharpe": sharpe(part.net),
                    "matched_sharpe": sharpe(control.net),
                    "drawdown": dd,
                    "matched_dd": c["drawdown"],
                    "dd_by_exposure": c["drawdown"] - market_dd,
                    "dd_by_timing": dd - c["drawdown"],
                }
            )
            labels = state.loc[part.decision]
            for key in ["phase", "shock", "regime"]:
                for label in labels[key].unique():
                    f = part[labels[key].eq(label).to_numpy()]
                    phases.append(
                        {
                            "market": m,
                            "strategy": strategy,
                            "group": key,
                            "label": label,
                            "n": len(f),
                            "next_mean": f.benchmark.mean(),
                            "next_abs": f.benchmark.abs().mean(),
                            "mean_weight": f.weight.mean(),
                            "upside_missed": f.missed_gain.sum(),
                            "downside_avoided": f.avoided_loss.sum(),
                            "linked_cost": f.fees.sum(),
                            "mean_net": f.net.mean(),
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "matched.csv", index=False)
    pd.DataFrame(phases).to_csv(dest / "phases.csv", index=False)
    return df
