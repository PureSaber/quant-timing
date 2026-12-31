import math

import pandas as pd
import pytest

from quant_timing.config import resolve_config
from quant_timing.position_models import build_position, ewma_vol_target
from tests.support import timing_config


def configured(**options):
    raw = timing_config()
    raw["position"] = {"model": "ewma_vol_target", "target_vol": 0.1, **options}
    return resolve_config(raw)["position"]


def test_ewma_second_moment_and_warmup():
    rules = configured(half_life=1, min_periods=2, annual_days=4)
    close = pd.Series([100, 110, 88, 88], index=pd.date_range("2025-01-01", periods=4))
    result = build_position(close, rules)
    expected = math.sqrt(4 * (0.1**2 + 0.2**2) / 2)
    assert result.regime.tolist()[:2] == ["warmup", "warmup"]
    assert result.realized_vol.iloc[2] == pytest.approx(expected)
    assert result.position_scale.iloc[2] == pytest.approx(0.1 / expected)
    pd.testing.assert_frame_equal(result.iloc[:3], build_position(close.iloc[:3], rules))
    external = pd.Series(0.2, index=close.index)
    assert build_position(close, rules, external).position_scale.iloc[2] == 0.2


def test_limits_and_missing_returns():
    rules = configured(half_life=1, min_periods=1, annual_days=1, floor=0.2, cap=0.7)
    data = pd.Series([0, 0.01, 0.95, float("nan")])
    assert ewma_vol_target(data, rules).position_scale.tolist() == [0, 0.7, 0.2, 0]
    defaults = configured()
    assert [defaults[k] for k in ("half_life", "min_periods", "annual_days")] == [20, 50, 242]


@pytest.mark.parametrize("name", ["half_life", "min_periods", "annual_days", "target_vol"])
def test_invalid_parameter(name):
    with pytest.raises(ValueError, match=name):
        configured(**{name: 0})
