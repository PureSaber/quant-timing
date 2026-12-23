import numpy as np
import pandas as pd
import pytest
from quant_timing.recovery import compare, reentry


def test_reentry_and_reset():
    target = pd.Series([1.0, 0.3, 1.0, 1.0, 1.0, 0.3])
    assert reentry(target, 5).tolist() == pytest.approx([1.0, 0.3, 0.5, 0.7, 0.9, 0.3])
    reset = pd.Series([False, False, True, False, False, False])
    assert reentry(target, 5, reset).tolist() == pytest.approx([1.0, 0.3, 1.0, 1.0, 1.0, 0.3])


def test_linked_costs_and_future_state():
    idx = pd.bdate_range("2020-01-02", periods=170)
    prices = pd.DataFrame({"X": 100 + np.sin(np.arange(170)) * 4}, index=idx)
    states = pd.DataFrame(
        dict(
            market="X",
            schema="quant-regime/daily-v1",
            observation_at=idx,
            available_at=idx,
            phase="ordinary",
            regime="risk_on",
        ),
        index=idx,
    )
    states.loc[idx[101:110], "phase"] = "selloff"
    summary, daily, folds = compare(prices, "X", states, train=90, gap=10, window=30)
    for frame in (summary, folds):
        np.testing.assert_allclose(
            frame.net - frame.benchmark,
            frame.avoided_loss - frame.missed_gain - frame.fees,
            atol=1e-12,
        )
    fast = daily.loc[daily.strategy == "stress_fast"]
    assert fast.weight.iloc[0] == 1 and fast.weight.iloc[1] == 0.3
    states.loc[idx[102], "available_at"] = idx[103]
    with pytest.raises(ValueError, match="session"):
        compare(prices, "X", states)
