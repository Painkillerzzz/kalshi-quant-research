# 订单管理与风控

本文定义 `src/kqr/oms/` 的状态机、恢复与限额规则。意图、成交与分录类型见 `src/kqr/ledger/types.py`，记账规则见 [replay-and-ledger.md](replay-and-ledger.md)。

## 1. 边界

- 这是 G6 的离线准备，只对本地模拟交易所验证，不代表 G6 已开始验收。
- 包内没有网络代码、主机地址、签名或密钥。执行适配器由外部注入，环境只接受 `synthetic`、`paper`、`replay`，传入 `prod` 或 `demo` 直接报错。仓库内没有能连到真实交易所的适配器。
- 现金、预留、费用与持仓只由账本记。OMS 只决定何时预留、何时声明终态，并在同一个 SQLite 事务里写意图日志与调用账本，因此两者不会一个成功一个失败。
- 具体额度由负责人确定。仓库内没有默认额度，测试中的数字均为合成。

## 2. 状态

```mermaid
stateDiagram-v2
  [*] --> REFUSED: 风控或账本拒绝
  [*] --> RESERVED: 预留与日志同一事务
  RESERVED --> NOT_SENT: 失效，或重启时确认从未发出
  RESERVED --> SENDING: 先落库，再发送
  SENDING --> REJECTED: 对方明确拒绝
  SENDING --> UNKNOWN: 超时、断线、重启、重复标识
  SENDING --> OPEN
  UNKNOWN --> OPEN: 查到
  UNKNOWN --> NOT_PLACED: 仅人工认定
  OPEN --> PARTIAL
  OPEN --> CANCEL_PENDING
  PARTIAL --> CANCEL_PENDING
  OPEN --> CLOSING: 对方已终态，成交未到齐
  PARTIAL --> CLOSING
  CANCEL_PENDING --> CLOSING
  CLOSING --> FILLED
  CLOSING --> CANCELED
```

图中省略了成交已到齐时直接进入 `FILLED` 或 `CANCELED` 的边。完整转移表在 `engine.py` 的 `TRANSITIONS`，表外转移报错并回滚。

| 规则 | 依据 |
|---|---|
| 结果未知时按 `client_order_id` 查证，**没有自动重发** | 官方：标识只在订单在场时保证查重，了结后可能立即可重用，所以同号重发也可能多出一张单（[Order Errors](https://docs.kalshi.com/getting_started/order_errors.md)） |
| “查不到”不等于“没下成”，预留不释放 | 官方：读接口异步更新，刚写入的订单可能暂时返回 `404` 或旧状态（同上） |
| `order_already_exists`、`order_in_progress` 归为未知，不归为拒绝 | 同上 |
| 撤单返回 `404` 不改变状态 | 官方：发到错误分片的撤单也返回 `404`，订单仍在场（同上） |
| 撤单请求不释放预留；终态后按对方声明的累计成交，未到齐的部分继续占用 | 任务书第 07 节 |
| 终态不回退，累计成交不减少 | 旧读取可能晚到 |

以上官方语义为**文档**级证据，本项目未用账户实测。

认定订单未下成须由人工调用 `resolve_absent`：至少两次查证为空、距发送超过 `settle_ns`、没有无主成交，并写明复核人、说明与证据。若事后该订单又出现，开 `order_resurfaced` 告警并撤单。

## 3. 成交

- 键为 `(exchange_index, fill_id)`，库本身绑定一个环境与账户。经济内容相同的重复回报忽略；同键不同内容开 `fill_conflict`，不入账。
- 回报只带外部订单号。订单号尚未知时先存为 `parked`，查到订单后自动入账。
- 市场、方向、价格、数量与订单矛盾，或账本拒绝入账时，存为 `held` 并告警，不丢弃。
- 停机、撤单在途、终态之后收到的成交照样受理。

## 4. 启动与对账

`sync()` 返回未解释的差异，为空之后才接受新意图。每次启动、每次人工解除告警后都须重新成功一次。

1. 打开库时取得文件锁并递增纪元号；核对状态表与日志逐条一致，不一致拒绝启动。
2. `RESERVED` 必定从未发出，释放预留。上次运行留下的 `SENDING` 转为 `UNKNOWN`。
3. 取对方挂单、持仓、现金与成交，逐张查证本方未了结订单。
4. 不属于本方的挂单、未知订单、未到齐或无主的成交、持仓与现金差异都算差异。差异持续超过 `settle_ns` 时开 `reconcile_mismatch`，须人工复核。

防双实例有两层：文件锁挡住同机第二个进程；每次写事务核对纪元号，锁文件被删时旧实例也写不进去，因而不能进入发送。两台机器各持一份库副本不在此保护范围内，须由部署保证单机，或由未来网关在账户层面互斥。

## 5. 限额

`RiskConfig.load` 的必填项如下。缺任何一项即为零额度，全部拒绝；写错名称或类型直接报错。

| 项 | 含义 |
|---|---|
| `accounts`、`environments` | 账户白名单（用别名，不写账户标识）与环境授权 |
| `order_e6` | 单笔最坏损失 |
| `market_e6`、`event_e6`、`station_day_e6`、`underlying_e6`、`account_e6` | 同市场、同事件、同站日、同标的、全账户 |
| `inflight_e6`、`inflight_orders` | 未了结订单的金额与张数 |
| `daily_loss_e6`、`drawdown_e6` | 当日亏损、自最高水位的回撤 |
| `risk_day_timezone` | 当日的时区 |
| `allow_resting` | 是否允许挂单，默认否 |

- 占用为持仓最坏损失加全部在途预留，不做跨市场抵扣。持仓市场分组不明时计入所有分组。
- 站日与标的由合约定义给出；两者都没有的市场拒绝。
- 超限时整笔拒绝；调用方允许缩量时按数量步长缩到放得下为止。FOK 不缩量。
- 损益由外部估值函数给出，须扣除外部资金进出，持仓按可清算下界估值。无法估值时拒绝新单。当日起点取前一日最后水位与当日首次估值的较高者。

## 6. 异常与恢复

任何未解除的告警都禁止新单。`tick()` 周期执行：查证未知订单、补发撤单、检查亏损限额；存在须复核的告警时撤掉全部挂单，返回仍可能在场的订单。

| 告警 | 解除方式 |
|---|---|
| `unknown_order`、`fills_missing` | 查证或成交到齐后自动解除，不能手工解除 |
| `unknown_order_overdue`、`duplicate_external_order`、`order_resurfaced`、`order_mismatch`、`foreign_order` | 人工复核 |
| `fill_unmatched`、`fill_invalid`、`fill_conflict`、`fill_not_booked`、`fill_after_close` | 人工复核 |
| `reconcile_mismatch`、`daily_loss`、`drawdown`、`manual_halt` | 人工复核 |

每条告警记录类型、影响市场、意图、开始与解除时刻、开启证据、恢复证据、复核人与说明。解除 `drawdown` 会把最高水位重置为当前值。停机不等于平仓：持仓与未确认的撤单一直计入风险。停机期间减仓单同样被拒，须先复核。

## 7. 测试

`tests/test_oms.py` 覆盖 O1、O2 与各规则；`tests/test_oms_crash.py` 在五个位置用 `SIGKILL` 杀死进程后恢复，并跑 25 组随机故障序列。测试中的账户是替身，见 `tests/oms_fakes.py`。

## 8. 未覆盖

- 改单与减量：首版没有这两种操作。
- 批量下单、限流预算、交易所时钟偏差：留待有真实网关时处理。
- 回放的异步投递：回放调度器分开投递请求与回报，需要一层适配。
