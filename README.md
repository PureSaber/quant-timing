# quant-timing

[减仓与恢复仓位实验、归因和状态输入约定](docs/RECOVERY.md) · 运行 `python -m quant_timing.recovery --help`。

统一实验对比通过`standard/metrics.json`的`backtest_stats`展示策略与基准的描述性全区间收益，并明确标注其不属于样本外验收指标。样本外结论继续使用测试折、`mean_excess_return`和`mean_matched_excess_return`；没有原始同口径指标的年化收益、Sharpe和回撤保持为空。`measurement_basis`记录实际区间和收益用途，不把全样本收益替换成独立前向证据。

指数与风格组合的研究层。它做两件事：

- 仓位择时：用已经走完的波动和窗口收益决定股票预算，其余放在现金。
- 风格择时：在大小盘、价值成长这两对风格之间做多头倾斜。

交易对象是指数和风格袖套，不是个股。规则写在配置里，验证段不搜索参数。样本外对照没有通过时，不会写出可供下游读取的 `position_scale.json`。

这不是价格预测，也不会下单。订单文件里的状态固定为 `target`。

## 时点

决策日收盘可以使用当天及更早的价格。这个权重赚的是下一根 K 线的收益，调仓成本也记在下一根 K 线上。信号不足时仓位是现金，不会外推成满仓。

完整约定和一笔三天的数字例子见 [研究契约](docs/RESEARCH_CONTRACT.md)。

## 运行

复现 Windows 环境可按 [ENVIRONMENT.md](ENVIRONMENT.md) 安装 Python 3.12 锁定依赖，激活后跳过下面的开发安装。起步配置直接读取仓内 `tests/fixtures/sleeves.csv`，每次运行请选择新的输出目录。

在 Quant Studio 中将 `quant-timing` 指向该环境的 Python，选择 `configs/combined.yaml` 绝对路径或配置 `QUANT_TIMING_CONFIG`。

1. 看历史表现，选择“指数与风格择时研究”（`timing-research`），预检后运行。没有新仓位时先查 `decision.json`。
2. 看收益来自哪里，在同一结果的归因面板核对资产、现金、期货和成本，逐日数据在 `attribution/daily.csv`。
3. 看改变仓位或风格的影响，另选“择时仓位与风格反事实”（`timing-counterfactual`）。该研究只比较固定候选，不发布仓位。

```powershell
python -m pip install -e ".[dev]"
python -m quant_timing preflight --config configs/combined.yaml
python -m quant_timing run --config configs/combined.yaml --out outputs/demo
python -m pytest -q
python -m ruff check src tests
```

`configs/position_only.yaml` 只做仓位择时，股票预算全部留在市场袖套。

已有研究配置可以先做原生只读预检：

```powershell
python -m quant_timing preflight --config configs/combined.yaml
```

预检与`run`共用来源解析、读取与静态业务校验，检查主市场/风格列、所需信号、现金或期货列、
外部仓位和宏观输入，以及是否存在带后续收益日期的滚动窗口。输出JSON包含原配置、配置摘要、
实际读取文件的SHA-256与修改时间、观察区间和结构性折数。预检不生成信号、权重、模拟账本、
泄漏审计或可发布仓位，也不写文件；动态覆盖、有效计分与最新仓位发布仍在完整研究中判断。

来源可显式声明`source.evidence_kind`为`synthetic`、`retrospective`或`user_provided`；缺省为
`unspecified`，不根据旧`source.mode`或文件名猜测。来源声明不是市场认证。
相对路径保持原有配置目录/其父目录的解析顺序，预检和执行都固定到实际找到的同一文件。
`run`重新读取并核对输入，在读取或研究期间变化时拒绝发布；输出目录不得包含来源文件。
新的`run_context.json`随整套产物原子发布，记录本次输入身份，不改动既有标准CSV口径。

结构性预检通过不保证最新仓位能发布。历史不足或最新仍处于预热时，运行保留阻断原因与标准
研究产物，不导出`position_scale.json`；宏观策略要求`hold_previous`时同样不发布新仓位。
全样本曲线仍只作描述，滚动测试折与因果审计单独判断，不据此声称正超额收益。

`preflight`和`run`都接受可选`--overrides`文件，目前只允许`cost_multiplier`（0至10，默认1），
同时缩放原`costs.bps`和`costs.impact_coef`，不修改原文件、资本、模型或窗口。覆盖文件也记录
输入指纹。新产物把滚动折、其CSV哈希、因果审计、仓位发布决定和CLI输入上下文纳入已被
清单哈希保护的`standard/metrics.json`，供Studio在独立上游环境核验展示；旧产物不会补写。

## 输出

| 文件 | 用途 |
| --- | --- |
| `position_scale.json` | 最新仓位系数和信号日期 `as_of`。当 `decision.json` 中的 `action` 为 `use` 时写出。 |
| `portfolio_overlay.yaml` | 把同一个系数抄到已有的 `quant-portfolio` 策略条目上。 |
| `style_weights.csv` | 每期的风格权重和现金。 |
| `position_history.csv` | 模型仓位、封顶后的仓位和特征。 |
| `decision.json` | 含 `use`、`hold_previous` 或 `blocked` 的完整决定。 |
| `validation/` | 走步折、泄漏审计和摘要。全样本收益只作描述。 |
| `standard/` | 与研究运行契约一致的收益、持仓、目标订单、成本和暴露。 |
| `attribution/daily.csv` | 策略和匹配敞口对照的逐日资产、现金、保证金、期货盈亏及两项模型成本；文件哈希绑定在标准metrics中。 |

持仓文件记录收盘调仓前的实际数量、金额和权重，`return_weight`用于上一笔决策的收益归因。期货和保证金使用各自的估值定义。所有产物验证成功后整体发布；导出失败不会提前发布仓位文件，非空输出目录拒绝覆盖。

新运行的`standard/metrics.json.return_attribution`给出描述性全区间与每个原生测试折的可加总贡献。
按每日的期初净资产连接贡献后，资产和现金收益、期货盈亏、基础成本及冲击成本的合计等于净收益。
每折独立以1为归因期初，沿用既有决策日筛选及次日收益，未另行建仓；重叠折不拼接、不增加独立样本。
匹配敞口贡献差属于账本分解，不单独证明仓位或风格的因果效应。详见[研究契约](docs/RESEARCH_CONTRACT.md)。

`standard/costs.csv.slippage`在新归因契约下仅记录配置bps对应的模型基础成本；非线性冲击单列到
`market_impact`，费用合计和原收益路径不变。这两项均不是独立成交参考价测得的真实滑点。
旧运行不补写、不重新解释其旧成本列；新版核验器仍可读取不含归因的旧标准产物。

## 固定仓位与风格反事实

`counterfactual`在运行任何候选前冻结协议和输入身份，分别重放原策略、取消仓位模型降档、
取消风格信号倾斜及联合干预；无风格模块时只运行前两项。保留原预热、现金、费用及后续约束，
不把模型档位为1解释为最终满仓，也不把风格倾斜为0.5解释为纯被动基准。

```powershell
python -m quant_timing counterfactual --config configs/combined.yaml --out outputs/paired
python -m quant_timing verify-counterfactual --run-dir outputs/paired
```

输出原生账本、分折效应、联合交互、分量差对账和可展开HTML报告。任一必需候选失败时，
整个候选族的效应结论不可用；所有候选均禁止发布下游仓位。协议在执行前固定，但历史结果
可能已被观察，不能因此称为盲测或新增前向证据。详见[固定反事实协议](docs/COUNTERFACTUALS.md)。

```mermaid
flowchart LR
  prices[指数与风格价格] --> study[quant-timing]
  regime[quant-regime 的 position_scale] --> study
  macro[宏观上下文] --> study
  study --> scale[position_scale.json]
  study --> weights[风格权重]
  scale --> paper[quant-paper-sim 现有读取]
  scale --> portfolio[quant-portfolio 配置项]
```

- **模拟盘**　在 `quant-paper-sim` 中将 `regime.path` 指向 `position_scale.json`。模拟盘读取 `position_scale`，按模拟信号日期校验 `as_of` 和数据时效。默认要求观测日与信号日一致。
- **策略组合**　将 `portfolio_overlay.yaml` 中的 `position_scale` 填入 `quant-portfolio` 对应的策略条目。

仓位模型可以是原来的三档规则，也可以是波动率目标、时间序列动量或均线趋势。风格可以按动量、估值差、盈利修正或拥挤度倾斜，并限制相对等权的偏离。现金可以用收益率或债券价格的涨跌，股票预算也可以用股指期货调到目标 beta。单日调仓幅度和回撤线在决策前生效。冲击成本和固定费用一起扣在下一根 K 线上。

**可选的指数加权控仓**　在已有配置中替换 `position` 段即可试用。原有 `vol_target` 仍按滚动标准差和 252 日年化计算。

~~~yaml
position:
  model: ewma_vol_target
  target_vol: 0.10
  half_life: 20
  min_periods: 50
  annual_days: 242
  floor: 0.0
  cap: 1.0
~~~

[模型](src/quant_timing/position_models.py)对日收益平方做指数加权，20 个交易日前的权重是今天的一半。用加权均值乘 242 再开方得到年化波动率，目标波动率除以估计值后限制在上下限内。例如目标 10%、估计 20% 时用一半预算。收盘后算出的仓位供后续交易使用。有效收益不足 50 个、当日收益缺失或波动率为零时，模型仓位为零。

真实指数对照：

```powershell
python tools/fetch_public_indices.py --futures-only --offline
python -m quant_timing compare --config configs/market_comparison.yaml --out studies/market_comparison
```

账本修复后的十二组公开对照见[2026-10-01回归重放](studies/market_comparison/2026-10-01-regression/README.md)，原表保留为历史结果。所有模型统一从2019-03-08开始，使用同一份截至2026-09-28的既有快照；这次重放不是新增样本外证据。期货序列可由已提交的单合约收盘价和独立交易日历离线重建，上市前及数据覆盖前不会生成价格。公开成交量只用于行业相对权重，不推算人民币容量；容量及参与率保持空值。完整数据口径见`data/public/SOURCE.md`。这些固定参数下的研究结果不构成收益承诺。

### 外部仓位上限

接入 `quant-regime` 时，将 `regime.combine` 设为 `cap`。模型仓位与外部上限取较小值。按用途选择一个文件。

- **最新目标**　`regime.snapshot` 指向含 `as_of` 和 `position_scale` 的 JSON。以价格序列的最后一天校验快照日期，上限只作用于最新目标仓位。
- **历史回测**　`regime.history` 指向含 `date` 和 `position_scale` 的 CSV。日期须唯一，预热结束后的每个决策日都要有可用上限。可在 `position_history.csv` 中对照模型仓位 `model_scale`、外部上限 `external_scale` 和最终系数 `position_scale`。

`regime.max_age_days` 指定观测值的最长有效天数，默认为 `0`，即只使用决策日当天的观测。

### 宏观输入

宏观序列不完整时必须声明 `baseline` 或 `hold_previous`。上下文完整但没有显式规则时，不改变仓位。

## 跨仓配置

择时研究读取 `quant-regime` 的状态文件，结果写入本次运行目录。模拟盘和策略组合分别在各自的配置中引用这些结果。
