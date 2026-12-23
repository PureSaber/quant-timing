import pandas as pd
import numpy as np
from quant_timing.rotation import backtest, summarize


def test_rotation_uses_only_matured_history_and_fills_after_signal():
    idx = pd.bdate_range("2022-01-01", periods=320)
    px = pd.DataFrame(
        np.exp(np.random.default_rng(73).normal(0, 0.01, (320, 3)).cumsum(0)),
        index=idx,
        columns=list("abc"),
    )
    regimes = pd.Series(np.where(np.arange(320) % 3, "risk_on", "high_vol"), index=idx)

    def run(data, bps=10):
        return backtest(data, regimes, start=idx[210], bps=bps)

    a = run(px)
    assert (a.trained_until < a.decision).all() and (a.decision < a.entry).all()
    assert len(summarize(a)) == 4
    assert (run(px, 0).net >= a.net).all()
    px.iloc[211:, 0] *= 3
    b = run(px)
    assert (a.names[a.decision == idx[210]] == b.names[b.decision == idx[210]]).all()
    row = a[a.strategy == "equal"].iloc[0]
    assert np.isclose((1 + row.gross) * 0.999, 1 + row.net)
