# 回放、费用与账本

## 1. 证据等级

| 等级 | 数据 | 可以报告 | 不可推断 |
|---|---|---|---|
| A | 已完结 K 线、标签 | 概率表现；下一可见报价的情景；同根线多路径上下界 | 触价即成交，真实可交易收益 |
| B | 逐笔与离散快照 | 延迟与深度折扣下的区间，缺失比例 | 快照间队列，精确撤单 |
| C | 连续快照与增量、逐笔、接收时间、规则及费用版本 | 可复现的撮合估计、容量与压力测试 | 真实优先级，无冲击成交 |

等级按市场区间标注，取该区间所有输入的最低档。混合样本分列，不合并成一个收益数字。市场全集与排除规则在运行前冻结，坏区间保留在分母。

## 2. 两条时间线

```text
交易所线   按 (market, clock) 或 ts_ms 维护真实可观测路径
策略线     事件在 available_at 投递给策略
订单       decision_time + 计算延迟 + 发单延迟 → 到达交易所线
回报       成交时刻 + 回报延迟 → 投递给策略
```

- V1 数据的 `available_at` 已含真实接收延迟，不再叠加行情延迟。
- 同源按源序号。跨源同刻且先后未知时，默认不利事件在前，并另跑反向排序。两者结论不同则如实报告区间。
- 不使用 ID 字典序推断先后。
- 策略只见已完成的分钟线。

## 3. Taker 撮合

1. 取订单到达时刻的对侧有效簿。簿状态不是 `valid` 时不成交，IOC 返回零成交，原因记为 `book_invalid`。
2. 按价优逐档吃至限价。IOC 撤余量，FOK 不足则全拒，GTC 余量转挂单（首版拒绝 GTC）。
3. 模拟自身消耗记入 `consumed(market, side, price)`，同一流动性不能被第二个意图再用。该价位公开量降到消耗量以下时，消耗量随之收缩；出现新增量时只有新增部分可用。
4. 历史路径不反映自身冲击，所以设参与率上限与可见深度折扣，二者写入清单。

Maker 首版关闭。未来的保守档沿用 hftbacktest 的 `RiskAdverseQueueModel` 语义：队前量只随同价主动成交减少，未知撤单不减。概率档与乐观档只作对照。

## 4. 费用

官方舍入规则（[依据](https://docs.kalshi.com/getting_started/fee_rounding.md)）：

```text
trade_fee      = ceil(model_fee, 1e-6)
aligned_change = floor(revenue - trade_fee, precision)     revenue 买入为负
rounding_fee   = (revenue - trade_fee) - aligned_change
accumulator   += rounding_fee
rebate         = precision 的整数倍，不超过 accumulator，且使净费不为负
net_fee        = trade_fee + rounding_fee - rebate
```

累积器按订单维护，跨 taker 与 maker 成交延续。`precision` 直接会员为 0.0001，非直接会员为 0.01。账户类别属于待验项，认证前必须由实际账单确认。

`quadratic` 模型费：`k × multiplier × C × P × (1−P)`。

[2026-07-07 官方费表](https://kalshi.com/docs/kalshi-fee-schedule.pdf)由负责人提供原件，开发侧逐项核对，与 PM 此前的核验一致。原件 SHA-256 为 `553b723a616911017054e36815bb8668c24cd879b11ff9fbfa5d0ef37f1ee623`，共 12 页，各页标注“2026-07-07 更新并生效”：

| 项 | 值 | 状态 |
|---|---|---|
| taker `k` | 0.07，默认乘数 1 | 原件第 1 页；与官方舍入文档算例一致（1 张、价 0.055 → 0.00363825） |
| maker `k` | 0.0175，默认乘数 0 | 原件第 1 页；首版不用 maker |
| 系列乘数与类型 | 以 `/series`、`/series/fee_changes` 与事件覆盖为准 | KXBTC15M 与 KXHIGHNY 当前为 `quadratic`、乘数 1，实测 |
| 2026-07-07 之前 | — | 无原文，标 `scenario`，不以现行费表认证旧收益 |
| 特殊品种 | 费表中另列 | KXBTC15M、KXHIGH 系列不在特殊品种表中，适用默认乘数；其他系列逐一确认后才标 `verified` |
| 账户舍入精度 | 直接会员 0.0001，否则 0.01 | **待验**，须由账户类别或真实账单确认。费表正文写明“费用加持仓成本”取整到 0.0001，附表示例却取整到 0.01，两者不能互证 |
| 返佣计划 | 不建模，不计入收益 | — |

### 手算样例

直接会员，`multiplier = 1`。这些数由 `tools/check_g0.py` 复算。

**F1**：卖盘 2 张 0.54、3 张 0.56，限价 0.55 买 4。IOC 成 2 撤 2；FOK 成 0。两者用独立初始簿。

| 项 | 值 |
|---|---:|
| revenue | −1.080000 |
| trade_fee | 0.034776 |
| 现金变动 | −1.114800 |
| rounding_fee | 0.000024 |

**F3**：价 0.55，共 3 张。

| 方式 | 净费合计 |
|---|---:|
| 一单一次成交 3 张 | 0.052000 |
| 一单分三次各 1 张 | 0.017400 + 0.017300 + 0.017300 = 0.052000 |
| 拆成三单各 1 张 | 0.017400 × 3 = 0.052200 |

## 5. 账本

### 分录

复式、只追加。科目：`cash_available`、`cash_reserved`、`position_cost`、`fees`、`settlement`、`realized_pnl`、`external_flow`、`adjustment`。每条分录带 `cause_id`（成交、结算、更正）与 `evidence_id`。更正用冲销加补记，不改旧行。现金与预留按 `(environment, subaccount, exchange_index)` 分户，权益汇总报告。首版 `subaccount` 固定为 0，其他值拒绝或隔离。分片号读自合约定义版本，不按类别推断（[依据](https://docs.kalshi.com/getting_started/balances.md)）。

### 预留

买入意图预留 `C × limit + fee(C, limit) + buffer`。`k × multiplier < 1` 时，单位成本 `p + k·m·p·(1−p)` 在 `[0,1]` 上单调递增，所以限价处即最坏价格，不需要另查中间价。`buffer` 覆盖多笔成交的舍入：上界取 `数量步数 × precision`，因为极小成交会让返还受净费非负约束而延后。撤单确认前不释放。

### 净额

买 NO 先平已有 YES，余量开 NO。平仓部分以 `1−q` 收入，等价于付 `q` 后一对 YES/NO 兑回 1 美元；`C × 1` 落在账户精度网格上，两种写法舍入一致。

### 每条分录后的恒等式

```text
cash_total = initial + external_flow + 成交净现金流 + 结算 + 调整 − 净费用
cash_total = cash_available + cash_reserved
cash_available ≥ 0
Σ借 = Σ贷
同一 fill_id 至多一条成交分录
```

任一不成立，该次运行标为失败，不产出收益。

权益 = `cash_total` + 持仓可清算价值。可清算价值用对侧可执行深度，不用中价。缺报价时给出 `[0, C]` 上下界。

### 结算

三个时刻分开：停止交易、结果公布、资金到账。到账前资金不可用。

| 结果 | YES | NO |
|---|---|---|
| `yes` / `no` | 1 / 0 | 0 / 1 |
| `scalar`，值 `s` | `s` | `1−s` |
| `floor` 类市场 | 隔离，不交易 | 同左 |
| 结果更正 | 冲销后按新值补记 | 同左 |

## 6. 归因

净损益只从实际分录计算。归因项（到期差额、提前退出、点差、深度滑点、延迟、未成交机会、费用、资金占用）用于解释，已体现在成交价中的成本不再扣一次。归因项之和与净损益的残差须为零或单列。
