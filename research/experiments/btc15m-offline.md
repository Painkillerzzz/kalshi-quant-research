# BTC 15 分钟：三模型同样本离线对照（BTC-02）

状态：**仅合成试跑**。没有使用真实行情，没有样本外结果，不支持任何收益结论。盲测段未开启。

## 口径

| 项 | 约定 |
|---|---|
| 样本全集 | #117 的决策样本，计划内每个刻钟、每个决策时点恰好一行。缺数、提前收盘、未见挂牌都留在分母里 |
| 切分 | 按 UTC 日滚动：训练至少 3 天并随轮次扩展、验证 2 天、测试 2 天，段间隔离 1 天，步长 2 天，共两轮。第 12 天隔离，第 13、14 天为盲测段，都不导出 |
| 模型 | `path_simulation`（候选）、`random_walk`（简单统计基线）、`market_mid`（市场隐含概率）；另可加 `table_softmax`（切片标量列上的线性 softmax，正则系数 0.001）。参数固定，不在样本上挑选 |
| 表格基线 | 训练、切分隔离与答案核对由 `kqr.learn.launch` 完成。与其他模型用同一批样本、同一份冻结请求；每轮只用截止前已可知的标签，填补用的中位数与缩放也只取自训练段。映射状态不进权重。缺盘口等由训练段中位数填补并另给缺失列，只有目标价缺失时放弃。只比较概率，不参加回放 |
| 概率指标 | Brier、对数损失、覆盖。比较只用全部模型都能回答的样本，区间按 UTC 日分块 |
| 执行 | 同一规则套在各模型的概率上：扣除估计费用后净优势超过门槛才下一张 IOC，限价放到净优势仍成立的最差一档，每份合约最多一单。门槛与数量是合成占位值 |
| 记账 | 委托、成交、费用、结算全部由回放引擎与账本完成，盈亏只取 `kqr.research` 的导出结果 |
| 不交易基线 | 样本外入口另跑的永不交易策略，每个预测者每轮一次，必须零委托、零盈亏，否则整批作废。只作交易层基线，不给概率分数 |
| 市场中价的预期 | 以中价为概率时净优势恒不为正，规则应当零委托。这是对规则的检查，与不交易基线是两回事，由用例核对 |
| 决策范围 | 每个测试段最后一小时只等结算。落在其中的时点两个实验都不作答，记为 `excluded:settlement_tail`，留在分母。只看时刻，与结果无关。评分的应答每轮每模型每样本恰好一条，缺行、重复或多出都拒绝，回放一侧不补算 |
| 结算依据 | 运行模型之前，把评分标签与回放将送达的结算逐份比对：结果、赔付、结算值、结算时刻、可知时刻、证据，另核对实际收盘与合约定义。不一致即停止，不留结果。回放结束后才可知的列为 `settled_after_replay`：评分可用，账本里是未结持仓。依据写进 `settlements.json`，摘要留在运行清单。打开哪些结算只由开发集已取用的合约与可知时刻决定：不在测试段内的，以及盲测段开始之时或以后才可知的，结果、结算值、结算时刻与证据在对账和回放之前抹去，因此封存段的内容坏了或改了，既不影响运行成败，也不影响任何输出。合成环境与标签库整份生成，属于可信的一方 |
| 版本 | `dataset_commit` 为构建样本的代码，`code_commit` 为本次运行的代码，登记库、交付与报告都用后者；有未提交改动时带 `+dirty.` 与改动摘要。登记库中的报告摘要指 `devset-report.json`，`report.json` 是增补后的文件，内含该摘要 |
| 压力 | 延迟加倍、可见数量减半、成交价差一档、三者同时、费用 1.5 倍与 2 倍 |
| 登记 | 概率与执行两个实验用同一切分，都在导出开发集之前登记；两边的概率按请求摘要逐条核对相同 |
| 尝试次数 | 三个预测者全部跑完时，登记库给出 4：执行实验的三个预测者各算一种配置，概率实验一种；加上表格基线仍是同一个概率实验的一次登记，基线数随之加一并用于校正。轮次与情景不另计，但逐次登记：执行 42 次（3 个预测者 × 2 轮 × 7 种情景），概率 2 次 |

概率指标与执行后指标分开报告，前者好不能推出后者好。

## 合成试跑

```bash
PYTHONPATH=src python -m kqr.samples.btc15m build --out /tmp/btc15m --days 14
PYTHONPATH=src python -m kqr.samples.btc15m compare --root /tmp/btc15m --out /tmp/btc15m-compare [--table]
```

约 3 分半。不带 `--table` 时 `predictions_sha256` 为 `970af62434350f1151d258d94dfbc8c2aa268dd027a24cc3cbe6ebd2c9b1ef74`；带上时另有表格基线的行，其余各行不变。`--table` 须装表格模型的可选依赖，其浮点结果不保证跨平台逐位相同。

合成数据的起始日移到 2026-01-15，因为模型的训练完成时刻不得早于信息截止。数字因此与此前版本不同，机制未变。

### 覆盖

全集 1176 行，入选 1050，未入选的是未见挂牌 98、提前收盘 28。盲测段 168 行与隔离日 84 行未导出。两轮测试段共 336 行：

| 去向 | 行数 |
|---|---|
| 四个模型都能评分 | 216（64.3%），40 份合约，4 个 UTC 日 |
| 未入选 | 未见挂牌 28、提前收盘 8 |
| 结算不可用 | 28 |
| 至少一个模型放弃 | 56 |

### 概率

| 模型 | 对数损失 | Brier（单边） |
|---|---|---|
| market_mid | 0.714 | 0.259 |
| path_simulation | 0.576 | 0.172 |
| random_walk | 0.628 | 0.168 |
| table_softmax | 0.891 | 0.241 |

候选减市场中价的对数损失为 −0.139，区间 [−0.650, 0.373]；减随机游走为 −0.052，区间 [−0.431, 0.327]；减表格基线为 −0.316，区间 [−1.000, 0.369]。只有 4 个日块，区间都含零，**不能判断谁更好**。合成盘口不是由指数推出的，所以市场中价偏弱是夹具的性质；表格基线第一轮只有 204 个训练样本，偏弱也不说明真实样本上的高低。

### 执行后

每格为第一轮、第二轮的净盈亏（美元，每单 1 张）与成交数 / 委托数。合成盘口与指数无关，这些数只说明链路能跑、压力会生效，**没有市场含义**。

| 情景 | path_simulation | random_walk |
|---|---|---|
| 基准 | 1.85、−0.22；44/44 | 2.22、−0.54；44/44 |
| 延迟加倍 | 1.89、0.27；43/44 | 1.77、−0.05；42/44 |
| 可见数量减半 | 1.84、−0.23；44/44 | 2.20、−0.55；44/44 |
| 差一档 | 1.63、0.05；43/44 | 1.67、−0.79；39/44 |
| 三者同时 | 1.65、0.06；43/44 | 2.13、−0.78；40/44 |
| 费用 1.5 倍 | 1.66、−0.41；44/44 | 2.03、−0.73；44/44 |
| 费用 2 倍 | 1.48、−0.60；44/44 | 1.84、−0.92；44/44 |

`market_mid` 在全部 14 次运行中零委托、零盈亏。压力下盈亏有时反而变好：合成盘口随机变动，成交少几单、换个价位就会改变结果，样本又太少，不能解读为稳健。基准情景每轮测试段结束时各有 2 笔未结算持仓，来自结算不可用的合约。结算核对：测试段 44 份合约中 40 份在回放内结算，4 份未结算，没有矛盾。

以基准情景第一轮的候选模型为例，168 行的去向为：成交 22，同一合约已下单 104，未过门槛 8，放弃 16，未入选 18。每次运行的去向都与全集行数相等，由用例核对。

### 已知限制

成交送达时若查不到费率，账户先搁置，等下一次回报再入账。若此时由别的订单的回报带动入账，而该订单恰好已补满，终态时刻就晚于成交送达时刻，导出会拒绝整次运行。这偏严，不会放过错误结果。用例：`test_replay_account_chain.py::test_已知限制_补满订单的成交曾被搁置时_导出拒绝而不是放行`。

## 开源对照

固定提交上读源码，未运行、未复制代码、未取用数据。许可证见 [数据部分的对照](../external-btc15m.md)。

| 上游 | 行为 | 本实验的做法 | 反例用例 |
|---|---|---|---|
| backtester [`sim.py:785-800`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/sim.py#L785-L800)，MIT | 看到卖价的同一秒按该价全成，入场无延迟 | 委托按延迟到达，对到达时的盘口成交 | `test_outofsample.py::test_doubled_latency_misses_a_quote_that_moves_away` |
| PredictionMarketBench [`simulator.py:231-273`](https://github.com/Oddpool/PredictionMarketBench/blob/611d66941717310858683278940df21c33c406f2/src/oddpool_bench/simulator.py#L231-L273)，声明 MIT | 成交后不扣深度，同一批 10 张可成交两次 | 同一流动性只能用一次 | `test_taker.py::test_同一流动性不能被第二张单再用` |
| mykalshi [`core.py:308-311`](https://github.com/NiccoloComati/mykalshi/blob/cbad363b4353077ab67e2250e4a9c978b2e932c7/mykalshi/research/engine/core.py#L308-L311)，无许可证 | 延迟按事件个数计 | 按纳秒计 | `test_replay_engine.py::test_请求按计算与发单延迟到达并对到达时刻的簿成交` |
| PredictionMarketBench [`portfolio.py:327-332`](https://github.com/Oddpool/PredictionMarketBench/blob/611d66941717310858683278940df21c33c406f2/src/oddpool_bench/portfolio.py#L327-L332) | 没下过单时成交率记 1.0 | 没有委托时成交率为空 | `test_trading_eval.py::test_no_orders_and_no_trades_do_not_fake_a_rate` |
| backtester [`sweep_run.py:36-42`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/sweep/sweep_run.py#L36-L42)；PredictionMarketBench [`example_agents.py`](https://github.com/Oddpool/PredictionMarketBench/blob/611d66941717310858683278940df21c33c406f2/examples/example_agents.py#L18-L260) | 基线是同一策略的固定参数，或随机、动量；没有市场中价 | 市场中价、随机游走、不交易三种，用同一批样本 | `test_btc15m_desk.py` |
| backtester [`sweep_run.py:115-118`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/sweep/sweep_run.py#L115-L118) | 一次切分、无隔离，1200 组参数都看过测试段 | 滚动切分、隔离一天，盲测段不导出 | `test_splits.py::test_windows_roll_forward_with_embargo_between_every_pair` |
| backtester [`sim.py:915-941`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/sim.py#L915-L941) | 每笔交易当作独立，标准误为 σ/√n | 按 UTC 日分块 | `test_stats.py::test_blocks_are_needed_when_days_are_correlated` |

借鉴：backtester 的 [`run_backtest.py:199-218`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/run_backtest.py#L199-L218) 把理想与真实之差拆成费用与价差，这里改为逐项情景；PredictionMarketBench 的不交易基线。未采用：两者的撮合、费用与年化夏普，原因见上表。

## 开始正式对照之前

1. [数据说明](../../docs/btc15m-dataset.md) 的“启动正式样本的最小条件”全部满足。待核准的规则映射只能用于探索，不得进入正式样本。
2. 盘口逐次认证（#125、#136）已合入，逐笔统计与它的联调用例在 `tests/test_btc15m_bookstore.py`（合成帧），仍须在真实录制上核对；盘口来源核实与预测全集逐时刻核对合入。
3. 波动率与历史窗口已统一到切片的 600 步指数之内，见[实验设计](btc15m.md)的参数网格；登记时照此冻结。
4. 门槛、数量、延迟与费用改为事先登记的真实值，不进公开仓库。
5. 足够多的日块。4 天的区间已宽到没有结论。
