# 外部仓库复核

在指定提交上读源码，未运行项目，未复现其业绩。许可按仓库根目录的 LICENSE 与包声明分别记录。未复制任何代码。

## 任务书列出的五个仓库

### clayve-one/kalshi @ `fd1b8d9`

许可：根目录与包声明均未见。**只取思路，不复制。**

| 位置 | 发现 | 处置 |
|---|---|---|
| `kalshi_bot/backtest/engine.py` `run` | 用小时线收盘报价在同一根线内成交，信号与成交同时 | 弃用。下单必须在决策之后到达 |
| 同上，`_execute` 与 `cash -= contracts*price` | 买 NO 记为负 YES，现金**增加** `C×P`，未冻结抵押；随后的预算又取自该现金 | 弃用。成为 F4 与 `cash_available ≥ 0` 的动机 |
| 同上，`settle_market` | 只认 yes/no，按 `close_time` 到账；标量结算落入末尾按最后标记价清算 | 弃用。见 N5 与三时刻结算 |
| `backtest/fees.py` | 整单向上取整到分，浮点 | 弃用，与现行百万分之一精度和累积器不符 |
| `data/external/forecast_backfill.py` | 每个有效小时取固定提前量再按日取最大 | 禁用，混入决策后的批次 |
| 策略接口、风控分层 | 结构清楚 | 参考 |
| [`data/orderbook_recorder.py:48-83`](https://github.com/clayve-one/kalshi/blob/fd1b8d9027bdc5f56aa2f6b25c6b020ca08e25b6/kalshi_bot/data/orderbook_recorder.py#L48-L83)、[`181`](https://github.com/clayve-one/kalshi/blob/fd1b8d9027bdc5f56aa2f6b25c6b020ca08e25b6/kalshi_bot/data/orderbook_recorder.py#L181) | 启动时按系列各取一页目录（上限 1000，不翻页），市场不去重；录制途中不再查询，新上市的合约录不到 | 弃用。本项目翻完全部页并定时重查。同一市场列出两次而时间不同时取并集是在审方案，见 #127，拟以其 `test_g1_disc_04_*` 验收，尚未合入 |
| [同上，`111-168`](https://github.com/clayve-one/kalshi/blob/fd1b8d9027bdc5f56aa2f6b25c6b020ca08e25b6/kalshi_bot/data/orderbook_recorder.py#L111-L168) | 满 200 条或 5 秒才提交，断线重连时丢掉尚未提交的一批；压缩与提交都在接收循环内 | 弃用。本项目先落盘再确认，接收与写盘分开（#96、#109） |

### NiccoloComati/mykalshi @ `cbad363`

许可：未见。**只取思路。**

| 位置 | 发现 | 处置 |
|---|---|---|
| `mykalshi/routing.py:63-85` | 给定时间范围时按成交切点拆两段 | 参考 |
| `routing.py:91` | 用 `close_time` 对比**成交**切点；没有使用已取回的 `market_settled_ts` | 成交路由可以成立，但不能照搬到市场与 K 线 |
| `routing.py:102-128` | 不给时间范围时只选一侧：已结算且历史侧有成交则只读历史，仍活跃则只读实时 | 跨切点的长周期市场会**静默缺一段**。本项目固定两侧都查 |
| `routing.py:158-179` | 合并后不去重 | 按 `trade_id` 去重 |
| `mykalshi/recorder.py:53,154` | 默认 10 秒轮询快照 | 只能作 B 级 |
| `recorder.py:72` | 输出文件以 `w` 打开，重启即清空 | 追加段文件 |
| `recorder.py:112` | 空盘口当作错误重试 | 空盘口是合法状态，须结合目录判断 |
| `orderbook.py:10-25` | 价格折算为整分再作字典键 | 亚分档位会冲突。本项目用 `_e4` |

### Oddpool/PredictionMarketBench @ `611d669`

许可：包声明 MIT，根目录无 LICENSE。样本数据授权未知，**不下载入库，不使用**。

| 位置 | 发现 | 处置 |
|---|---|---|
| `src/oddpool_bench/maker_queue.py:51-98` | 主动成交先消耗队前量 | 作保守档对照 |
| `maker_queue.py:187-189` | 该价位已有自己的订单时，不更新队前量，两单之间新进的外部量被忽略 | 后下的单会过早成交，写成 maker 阶段反例 |
| `maker_queue.py` `update_env_from_snapshot` | `reconciled` 模式把全部减少都算到队前 | 只作乐观上界 |
| 整数分、整数张 | 不支持亚分与小数张 | 不沿用 |
| episode 布局、可见性隔离 | 清楚 | 参考 |

### Charlesganu2004/kalshi-15m-backtester @ `ad8b002`

许可：根目录 MIT。

| 位置 | 发现 | 处置 |
|---|---|---|
| `backtest/sim.py:149-178` | 用有理数实现单次成交的新舍入规则 | 与本项目 F1 手算同规则。它没有跨成交累积器，不能替代 |
| `sim.py:106-121` | 价格网格写死 | 本项目读 `price_ranges` |
| README 第 17 行 | 同一时间戳的多笔成交按 ID 排序与按价优排序，每笔收益不同，且作者说明接口顺序不是成交顺序 | 直接支持“ID 不代表先后”和双向排序敏感性 |
| README 第 55 行 | 换参数后部分样本因缺逐笔被跳过，会告警 | 本项目把跳过计入分母 |
| 一分钟线上下界 | 方法诚实 | A 级采用同样思路 |

### Viprasol-Tech/kalshi-trading-bot @ `e766747`

许可：根目录 MIT。

| 位置 | 发现 | 处置 |
|---|---|---|
| `src/kalshi_bot/backtesting/engine.py:143-158` | 按订单自己的限价立即成交，不看对侧报价，不查现金 | 只够信号冒烟 |
| `engine.py:119,156` | 费用为每张固定分数，默认 0 | 弃用 |
| `engine.py:177` | 用最后成交价标记权益，无到期结算 | 弃用 |
| 策略注册、风险配置 | 可参考 | 下单实现不接入 |

## 成熟引擎对照

只看与本次决策有关的部分，固定到 2026-12-31 的最新提交。

| 项目 | 提交 | 许可 | 结论 |
|---|---|---|---|
| [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) | `db13a64` | LGPL-3.0 | `BinaryOption` 有到期与事件 ID，价格步长可用登记的分段方案。双时间戳 `ts_event` / `ts_init` 与本项目信封同向。不直接采用：本项目需要可见性档位、订单级费用累积器与按分片现金，均需自行扩展。是否已有部分支持未逐项核实 |
| [hftbacktest](https://github.com/nkaz001/hftbacktest) | `5f3ec40` | MIT | `RiskAdverseQueueModel` 只随成交前进，`ProbQueueModel` 先扣成交再归因数量减少，避免重复计算。maker 阶段采用同样语义 |
| [LEAN](https://github.com/QuantConnect/Lean) | `ea76fb1` | Apache-2.0 | 本轮仅核对许可与模块位置，未深入。不采用，C# 运行时不合适 |
| [VectorBT](https://github.com/polakowo/vectorbt) | `68f943b` | 含 Commons Clause | 限制销售，向量化假设不适合事件级撮合。不采用 |
| [Freqtrade](https://github.com/freqtrade/freqtrade) | `885588a` | GPL-3.0 | 采用其诊断思路：截断未来数据后重算，比较信号是否改变。只取方法，不引代码 |

## 千策库

首版不依赖。本轮未读取该库，因此不对其复用价值下结论。
