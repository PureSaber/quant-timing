import json
import pandas as pd
import pytest
from quant_timing.io import read_position_scale, load_scale_history
from quant_timing.macro_history import apply_macro_history
from quant_timing.study import run_study
from quant_timing.walkforward import _drawdown
from tests.support import sample_prices, timing_config


def test_cap_after_slew_and_fallback():
    prices = sample_prices()
    raw = timing_config()
    raw.update(
        position=dict(model="tsmom", return_window=1, floor=1, cap=1),
        regime=dict(combine="cap", history="daily.csv"),
        constraints=dict(max_daily_change=0.05),
        macro=dict(incomplete_policy="baseline", baseline_scale=0.9),
    )
    external = pd.Series(1.0, index=prices.index)
    external.iloc[-2] = 0.3
    result = run_study(prices, raw, regime_history=external, audit=False)
    assert list(result.position.position_scale.iloc[-2:]) == pytest.approx([0.3, 0.35])
    external.iloc[-1] = 0.3
    capped = run_study(
        prices, raw, regime_history=external, macro={"complete": False, "values": {}}, audit=False
    )
    assert capped.latest["position_scale"] == 0.3
    raw["regime"] = dict(combine="cap", snapshot="snap.json")
    assert run_study(prices, raw, regime_snapshot=0.3, audit=False).latest["position_scale"] == 0.3


def test_stale_and_future(tmp_path):
    p = tmp_path / "state.json"
    for day in ["2024-02-01", "2024-02-03", None]:
        p.write_text(json.dumps({"as_of": day, "position_scale": 0.2}))
        with pytest.raises(ValueError):
            read_position_scale(p, decision="2024-02-02")
    p.write_text(json.dumps({"as_of": "2024-02-01", "position_scale": 0.2}))
    assert read_position_scale(p, decision="2024-02-02", max_age_days=1) == 0.2
    p.write_text("date,available_at,position_scale\n2025-01-02,2025-01-03,0.1")
    with pytest.raises(ValueError):
        load_scale_history(p)
    raw = timing_config()
    raw["regime"] = dict(combine="cap", history="old.csv")
    prices = sample_prices()
    with pytest.raises(ValueError, match="cover"):
        run_study(prices, raw, regime_history=pd.Series(0.5, index=prices.index[:1]))


def test_older_revision_and_initial_drop():
    history = pd.DataFrame(
        dict(
            series=["X"] * 3,
            date=["2024-01-01", "2024-02-01", "2024-01-01"],
            available_at=["2024-02-01", "2024-03-01", "2024-03-03"],
            value=[1, 2, 9],
        )
    )
    rules = {"rules": [dict(series="X", compare="above", level=5, scale_cap=0.2)]}
    s = pd.Series([1.0, 1.0], index=pd.to_datetime(["2024-03-02", "2024-03-04"]))
    assert apply_macro_history(s, history, rules).tolist() == [1.0, 1.0]
    assert _drawdown(pd.Series([-0.1, 0.01])) == pytest.approx(-0.1)
