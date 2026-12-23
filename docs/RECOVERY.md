# 减仓、恢复速度和收益归因

先按相邻 [Regime 状态研究](../../quant-regime/docs/STATE_RESEARCH.md) 生成 hs-study，然后从 Timing 根目录执行。

```powershell
python -m quant_timing.recovery --prices data/public/indices.csv --market hs300 --states ../quant-regime/state/hs-study/states.csv --out outputs/hs-recovery
python tools/sync_state_rules.py ../quant-regime --check
```

状态的唯一维护源是 quant-regime/src/quant_regime/state_rules.py。为兼容单独安装，Timing 随包携带自动生成的副本。更新时运行上面的同步命令并去掉 --check，随后再次核对。仓位映射、成本和研究账本仍由 Timing 维护。

固定比较满仓、训练期平均仓位、原三档、15% 目标波动率，以及四种减仓政策。selloff 或 drawdown 期间把目标降到 30%，解除后分别立即恢复、每天恢复 20 个百分点、每天恢复 10 个百分点。第四种政策在每天恢复 10 个百分点的基础上，检测到 rebound 后立即回满。波动率目标用 20 日实现波动率，仓位最高 100%。这些参数不在测试集内调优。

前 500 日确定固定仓位，间隔 20 日，按 120 日整折计分。原生 simulate 在连续账本上执行，交易后持有下一段收盘收益，现金零收益。三组对照分别用单边成本 10 个基点、额外滞后一个交易日、成本翻倍。输出 summary、daily、folds，不导出可供账户读取的仓位。

每个收益期用策略期初净值乘以之后基准的累计增长因子，连接减仓避开的亏损、错过的上涨和换手费用。前者减后两者等于策略期末净值与满仓的差，逐折独立核对。归因分量包含复利连接效应，不能当成独立可实现的收益。测试区间没有开盘成交证据，不应据此宣称交易可执行。

## 输入约定

regime.history 是按当地交易日标记的 CSV，至少有 date 和 position_scale，若含 observation_at、available_at 也应与该日期一致。regime.snapshot 需有 as_of，只对最新目标生效。二者都默认同日，显式的 regime.max_age_days 允许沿用以前的记录，单位为自然日。历史上限在调速和宏观回退之后仍然有效。业务层面的不可成交由执行系统独立处理。

宏观历史在可见的记录中先按观测期、再按版本发布时间选择。日期型决策在与显式时间戳比较时按 UTC 零点解释；当日上午或下午才可见的数值从下一次日频决策使用。单日宏观上下文只影响发布，不重算历史。外部仓位上限优先于缺失宏观基线。回撤从期初净值 1 开始计算。
