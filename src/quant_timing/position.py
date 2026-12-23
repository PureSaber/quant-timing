from __future__ import annotations

import numpy as np
import pandas as pd
from quant_timing._state_rules import classify, daily_states


def classify_position(
    vol_percentile: object, window_return: object, rules: dict
) -> tuple[str, float]:
    label = classify(vol_percentile, window_return, rules)
    return label, 0.0 if label == "warmup" else float(rules[label + "_scale"])


def position_history(
    close: pd.Series, rules: dict, external: pd.Series | None = None
) -> pd.DataFrame:
    features = {
        key: rules[key]
        for key in (
            "vol_window",
            "vol_lookback",
            "return_window",
            "vol_percentile_threshold",
            "risk_off_return",
        )
    }
    state = daily_states(close, **features)
    scales = {key: float(rules[key + "_scale"]) for key in ("risk_on", "risk_off", "high_vol")}
    scale = state.regime.map({**scales, "warmup": 0.0})
    history = state.assign(model_scale=scale, position_scale=scale, external_scale=np.nan)
    if external is not None:
        return apply_external_cap(history, external)
    return history


def apply_external_cap(
    history: pd.DataFrame, external: pd.Series, *, max_age_days=0
) -> pd.DataFrame:
    """Cap model scale by the last published external scale at or before each date.

    A scale published after the decision date is not eligible. Mature decisions with no
    eligible external scale fail instead of falling back to the uncapped model.
    """
    if external.empty:
        raise ValueError("external position_scale history is empty")
    if (
        not external.index.is_unique
        or external.index.hasnans
        or not np.isfinite(external.to_numpy(dtype=float)).all()
        or not external.between(0, 1).all()
    ):
        raise ValueError("invalid external position_scale series")
    aligned = external.sort_index().reindex(
        history.index, method="ffill", tolerance=pd.Timedelta(days=max_age_days)
    )
    mature = history["regime"].ne("warmup")
    if (mature & aligned.isna()).any():
        raise ValueError("external position_scale does not cover every mature decision")
    capped = history.copy()
    capped["external_scale"] = aligned
    capped.loc[mature, "position_scale"] = np.minimum(
        capped.loc[mature, "model_scale"].to_numpy(dtype=float),
        aligned.loc[mature].to_numpy(dtype=float),
    )
    return capped
