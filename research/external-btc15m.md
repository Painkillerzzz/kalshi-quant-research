# BTC 15 分钟：数据、标签与事件时钟的上游源码对照

在固定提交上读源码，未运行上游程序，未复制代码，未取用其数据。下文上游行为由静态阅读得出；右侧反例是本仓库可断网运行的合成用例，在 `tests/test_btc15m_slices.py`，用例名省去 `test_` 前缀。执行、费用与盘口方面的对照见 [external-repos.md](external-repos.md)。

| 项目与提交 | 许可证 | 用法 |
|---|---|---|
| [kalshi-15m-backtester](https://github.com/Charlesganu2004/kalshi-15m-backtester/tree/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef) `ad8b002` | 根目录 MIT | 取思路 |
| [PredictionMarketBench](https://github.com/Oddpool/predictionmarketbench/tree/611d66941717310858683278940df21c33c406f2) `611d669` | README 与包声明 MIT，无 LICENSE 文件；附带行情的授权未知 | 取思路，不取数据 |
| [mykalshi](https://github.com/NiccoloComati/mykalshi/tree/cbad363b4353077ab67e2250e4a9c978b2e932c7) `cbad363` | 未见 | 只取思路 |

## 合约全集与目标价

| 上游位置 | 上游行为 | 本项目的行为 | 反例 |
|---|---|---|---|
| backtester [`backtest/fetch.py:132-152`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/fetch.py#L132-L152) | 全集取 `status=settled` 的市场。未结算、未返回的刻钟从分母里消失，无从得知少了几个 | 由日历枚举每个刻钟；没观测到挂牌的留一行并写原因 | `unlisted_and_unpublished_strike_stay_in_the_denominator` |
| 同上 | `floor_strike` 取自事后的市场记录，没有首次可见时刻 | 目标价按决策时可见的定义取；公布前写 `strike_pending` | 同上；`first_visible_time_restarts_when_the_strike_changes` |
| mykalshi [`research/universe.py:104-147`](https://github.com/NiccoloComati/mykalshi/blob/cbad363b4353077ab67e2250e4a9c978b2e932c7/mykalshi/research/universe.py#L104-L147) | 全集取自搜索结果，`limit` 截断后清单只记剩下的个数 | 计划内每个刻钟、每份合约恰好一次，否则报错 | `plan_must_name_each_quarter_and_contract_once` |

借鉴：mykalshi 为全集的条件算稳定摘要，并记抓取时刻；本项目的清单同样写入条件与内容摘要。

## 缺失与逐笔

| 上游位置 | 上游行为 | 本项目的行为 | 反例 |
|---|---|---|---|
| PredictionMarketBench [`data.py:244-260`](https://github.com/Oddpool/predictionmarketbench/blob/611d66941717310858683278940df21c33c406f2/src/oddpool_bench/data.py#L244-L260) | 没有逐笔文件时返回空列表，与“没有成交”同形 | 没有逐笔频道自己的覆盖证明，统计写 `window_unproven`；有证明才给零 | `zero_trades_needs_proof_from_the_trade_feed_itself` |
| 同项目 [`data.py:190-203`](https://github.com/Oddpool/predictionmarketbench/blob/611d66941717310858683278940df21c33c406f2/src/oddpool_bench/data.py#L190-L203)；mykalshi [`engine/replay.py:30-34`](https://github.com/NiccoloComati/mykalshi/blob/cbad363b4353077ab67e2250e4a9c978b2e932c7/mykalshi/research/engine/replay.py#L30-L34) | 缺字段时填默认值：前者价格与数量为 0、方向为 yes，后者数量为 1 | 逐笔取自已校验的盘口库；特征值要么有数，要么有原因 | `missing_trade_proof_shows_in_the_coverage_report` |
| backtester [`fetch.py:177-202`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/fetch.py#L177-L202) | 翻到第 500 页即停，不标明未取完 | 特征窗口未被证明全部覆盖时不给统计，并逐秒标出哪些秒没有证明 | `zero_trades_needs_proof_from_the_trade_feed_itself` |
| mykalshi [`research/websocket.py:300-340`](https://github.com/NiccoloComati/mykalshi/blob/cbad363b4353077ab67e2250e4a9c978b2e932c7/mykalshi/research/websocket.py#L300-L340) | 记下 `sid`、`seq`，但不核对断号；收不到消息超时即停，不留断档记录 | 覆盖证明由盘口库按序号得出，断号即作废，经 `TradeProofs` 接入 | `trade_proofs_kept_by_the_book_store_are_used_unchanged` |

借鉴：backtester 的 [`parse_market`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/sim.py#L244-L281) 前向填补缺失分钟，但另列 `missing`。本项目不填补，只保留“缺了哪些”这一半。mykalshi 同时留下交易所时刻、收到时刻与原始消息，与本项目的证据格式同向。

## 事件时钟与未来信息

| 上游位置 | 上游行为 | 本项目的行为 | 反例 |
|---|---|---|---|
| backtester [`sim.py:700-715`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/sim.py#L700-L715) | 由逐笔重建的每秒报价，夹在**同一分钟** K 线的最高与最低之间。分钟未结束时这两个数还不存在 | 只读决策时刻已可见的记录；改写全部未来记录，切片逐字不变 | `future_records_never_change_a_slice` |
| mykalshi [`engine/replay.py:68-71`](https://github.com/NiccoloComati/mykalshi/blob/cbad363b4353077ab67e2250e4a9c978b2e932c7/mykalshi/research/engine/replay.py#L68-L71) | 时钟优先取交易所时刻，没有才取收到时刻，等于假定零延迟 | 源时刻与可见时刻分开，只按可见时刻判断；迟到的秒在决策时等同未到；收到时刻早于成交时刻超过 5 秒的，时钟不可信，证明作废 | `late_and_lost_seconds_look_the_same_at_decision_time`、`a_clock_off_by_more_than_allowed_voids_the_proof` |
| PredictionMarketBench [`simulator.py:136-178`](https://github.com/Oddpool/predictionmarketbench/blob/611d66941717310858683278940df21c33c406f2/src/oddpool_bench/simulator.py#L136-L178) | 每个事件只有一个时刻，没有收到时刻 | 同上；整段推导的量取全部输入中最晚的可见时刻 | `trade_window_ends_where_the_proof_ends_and_is_visible_no_earlier_than_the_proof` |

借鉴：PredictionMarketBench 把同刻事件的次序写死（盘口先于逐笔，结算最后），并说明是为防泄漏；本项目由回放的同刻策略统一处理。backtester 指出同一时间戳的多笔成交不能按 ID 定先后；本项目的逐笔统计只用总量，不依赖同刻次序。

## 标签与切分

| 上游位置 | 上游行为 | 本项目的行为 | 反例 |
|---|---|---|---|
| PredictionMarketBench [`data.py:51-71`](https://github.com/Oddpool/predictionmarketbench/blob/611d66941717310858683278940df21c33c406f2/src/oddpool_bench/data.py#L51-L71) | 未结算的市场直接跳过，不计数 | 未结算的没有标签行，样本仍在全集，不当作 NO | `shared_store_roundtrip_report_and_labels` |
| mykalshi [`lifecycle.py:238-276`](https://github.com/NiccoloComati/mykalshi/blob/cbad363b4353077ab67e2250e4a9c978b2e932c7/mykalshi/research/lifecycle.py#L238-L276) | 缺结算事件时，由事后取回的市场信息补一条，时刻写成结算时刻 | 标签另存，带证据与最早可知时刻，特征构建读不到 | `results_must_match_the_planned_quarter_and_carry_evidence`、`command_line_rebuild_is_identical_and_labels_cannot_reach_features` |
| backtester [`backtest/sweep/sweep_run.py:116`](https://github.com/Charlesganu2004/kalshi-15m-backtester/blob/ad8b0023b62ac6a3e08067ec78b4e41861eee2ef/backtest/sweep/sweep_run.py#L116) | 按收盘时间切一次训练与留出，之间没有隔离；上千套参数在同一段上比较 | 同一合约的七行同组；滚动切分、隔离与登记由 `kqr.research` 负责，见 [研究口径](../docs/research-protocol.md) | 随模型对照的改动另附 |

## 未采用

- 用 K 线或逐笔反推盘口：本项目直接录盘口，断档写缺失。
- 轮询快照与按搜索结果定全集：会漏，且无从得知漏了多少。
- PredictionMarketBench 的真实行情样本：授权未知，不下载入库。
- 三个项目都没有结算指数（BRTI）的逐秒数据，也没有“距收盘固定时点”的概率样本，这部分没有可对照的实现。检索范围为上述提交的全部 Python 源码，关键词 `brti`、`settlement index`、`cf benchmarks`，不分大小写，均无命中。
