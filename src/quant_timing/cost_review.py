"""Reprice the cash TSMOM study against two controls without publishing positions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quant_timing.book import simulate
from quant_timing.config import load_yaml, resolve_config
from quant_timing.inputs import input_paths, load_market
from quant_timing.preflight import identify_sources
from quant_timing.study import run_study
from quant_timing.walkforward import iter_folds, score_folds


def frozen_control(target: pd.Series, training_rows: int) -> pd.DataFrame:
    """Freeze the initial training mean at the last training close, never backfill."""
    if not 1 <= training_rows < len(target):
        raise ValueError("Expected training history and a later evaluation period")
    history = target.iloc[:training_rows]
    if not history.between(0, 1).all():
        raise ValueError("Invalid training weights")
    fixed = pd.Series(0.0, index=target.index)
    fixed.iloc[training_rows - 1 :] = history.mean()
    return pd.DataFrame({target.name: fixed, "CASH": 1 - fixed})


def metrics(series: pd.Series) -> dict:
    if series.empty or not np.isfinite(series).all():
        raise ValueError("Incomplete return history")
    nav = (1 + series).cumprod()
    return {
        "net": float(nav.iloc[-1] - 1),
        "max_drawdown": float((nav / nav.cummax().clip(lower=1) - 1).min()),
        "volatility": float(series.std() * np.sqrt(252)),
    }


def review(config: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    config = config.resolve()
    original = identify_sources({"config": config})
    raw = load_yaml(config)
    raw["position"] = {"model": "tsmom", **raw["models"]["tsmom"]}
    raw["style"] = None
    raw["overlay"]["mode"] = "cash"
    settings = resolve_config(raw)
    if settings["cash"]["mode"] != "price" or settings["activity_unit"] == "CNY":
        raise ValueError(
            "Requires bond price proxy and non-monetary activity, as in market_comparison.yaml"
        )
    paths = {"config": config, **input_paths(raw, settings, config)}
    sources = identify_sources(paths)
    if sources["config"] != original["config"]:
        raise ValueError("Configuration changed during loading")
    prices, inputs = load_market(raw, settings, config)
    result = run_study(prices, raw, **inputs)
    if result.summary["status"] != "complete" or not result.summary["leakage_passed"]:
        raise ValueError("Original study did not pass its causal checks")
    market = settings["market"]
    validation = settings["validation"]
    folds = iter_folds(prices.index, **validation)
    folds = [f for f in folds if f["test_end"] < prices.index[-1]]
    if not folds:
        raise ValueError("No complete test fold including the final return")
    trained = frozen_control(result.weights[market], validation["train_size"])
    controls = {
        "每日股债各半": pd.DataFrame({market: 0.5, "CASH": 0.5}, index=prices.index),
        "训练期平均仓位": trained,
    }
    base = settings["impact_coef"]
    rows, details = [], []
    for coef in sorted({0.0, base / 2, base, 2 * base}):
        for label, control in controls.items():
            path = simulate(
                result.weights,
                control,
                prices,
                market,
                settings["costs_bps"],
                cash_returns=inputs["cash_yield"].fillna(0),
                impact_coef=coef,
            )
            if coef == base and not np.allclose(
                path.net_return.iloc[1:], result.realized.net_return.iloc[1:], rtol=0, atol=1e-12
            ):
                raise ValueError("Cost replay disagrees with original ledger")
            scored = score_folds(path, folds)
            if not scored.n_decisions.eq(validation["test_size"]).all():
                raise ValueError("Incomplete evaluation fold")
            paired = scored.matched_excess_return
            details.append(scored.assign(control=label, impact=coef))
            rows.append(
                {
                    "control": label,
                    "impact": coef,
                    "target": float(control[market].iloc[-1]),
                    "mean_fold_excess": float(paired.mean()),
                    "positive_folds": int((paired > 0).sum()),
                    "folds": len(scored),
                }
            )
    if identify_sources(paths) != sources:
        raise ValueError("Inputs changed during review")
    active = metrics(result.realized.net_return.iloc[1:])
    gross = metrics(result.realized.gross_return.iloc[1:])
    table = pd.DataFrame(rows)
    lines = [
        "# 择时是否值得多次调仓",
        "",
        f"原配置的完整历史净收益为 {active['net']:.2%}，扣费前为 {gross['net']:.2%}。"
        f"扣费后最大回撤为 {active['max_drawdown']:.2%}，扣费前为 {gross['max_drawdown']:.2%}。",
        "回撤控制沿用扣费前的仓位收益路径，不能据此推断净值止损上限。",
        "",
        f"下表只汇总 {len(folds)} 个完整历史测试折。每折净收益差为择时减对照，正数代表择时领先。"
        f"基础成本固定为 {settings['costs_bps']:g} 个基点，原冲击系数为 {base:g}。",
        "",
        "| 对照 | 股票目标 | 冲击系数 | 每折平均净收益差 | 领先折数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in table.itertuples():
        lines.append(
            f"| {row.control} | {row.target:.2%} | {row.impact:g} | {row.mean_fold_excess:+.2%} | {row.positive_folds}/{row.folds} |"
        )
    lines.extend(
        [
            "",
            "训练期平均仓位只使用第一个训练窗口，在其最后一个收盘日确定，此后保持固定比例。"
            "两组对照均按日恢复目标权重，现金部分使用配置中的债券代理。各折沿用连续账本。",
            "",
            "冲击成本为系数乘以单边换手的 1.5 次方。只有成交量，无法校准金额参与率。"
            "本次固定目标路径改变成本，使用已查看的历史，不能作为新样本或选择费用参数的依据。",
        ]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        table.to_csv(staged / "summary.csv", index=False)
        pd.concat(details).to_csv(staged / "folds.csv", index=False)
        (staged / "review.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        (staged / "inputs.json").write_text(
            json.dumps(
                {
                    "inputs": sources,
                    "config": raw,
                    "full_sample_net": active,
                    "full_sample_gross": gross,
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf8",
        )
        staged.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/market_comparison.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.config, args.out)
