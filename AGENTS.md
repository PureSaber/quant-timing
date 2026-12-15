# quant-timing

仓位择时和风格择时研究层。

复现环境见 [ENVIRONMENT.md](ENVIRONMENT.md)。使用已提交的 `tests/fixtures/sleeves.csv`，日常运行无需重新生成。Studio 的两个模板共用 `quant-timing` 解释器及 `QUANT_TIMING_CONFIG` 输入。

```powershell
python -m pip install -e ".[dev]"
python -m quant_timing preflight --config configs/combined.yaml
python -m quant_timing run --config configs/combined.yaml --out outputs/demo
python -m pytest -q
python -m ruff check src tests
```

改归因时核对 `tests/test_attribution.py` 中的手算对账和重叠折。改固定对照时按 [协议](docs/COUNTERFACTUALS.md) 运行 `tests/test_counterfactual.py`，并用 `python -m quant_timing verify-counterfactual --run-dir outputs/paired` 核对已有对照目录。普通研究的发布原因见 `decision.json`。

下游只读取发布出的 `position_scale`。不要把研究订单当成已发送委托。
