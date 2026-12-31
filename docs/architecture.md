# 系统架构

本文定义边界、进程、数据流、执行隔离与部署。字段级合同见 [data-contracts.md](data-contracts.md)，协议事实见 [kalshi-protocol.md](kalshi-protocol.md)，撮合与记账见 [replay-and-ledger.md](replay-and-ledger.md)。同一决定只写在一处，取舍理由在 [DECISIONS.md](../DECISIONS.md)。

## 1. 边界

- 范围：普通二元合约，单用户自营，无杠杆，分钟决策，事件级记录。
- 排除：组合（`KXMVE*`）、RFQ 与 cover 市场（`KXRFQ*`）、保证金、永续、跨平台、自动实盘。
- 异常支付（`result=scalar`、`settlement_bounds_type=floor`）不在策略范围，但必须能入账或隔离。异常结算在历史上真实出现过，不是理论情形。
- G6 之前仓库内不存在任何下单、撤单、改单或转账代码。这是代码缺失，不是开关关闭。

## 2. 进程与权限

```mermaid
flowchart LR
  subgraph R[recorder 进程 · 只读密钥]
    CAT[市场目录] --> SEG
    REST[REST 分页] --> SEG[原始段文件]
    WS[WebSocket] --> SEG
    EXT[外部数据] --> SEG
    SEG --> CK[(检查点与清单 SQLite)]
  end
  subgraph B[builder 批处理 · 无网络 无密钥]
    SEG --> STD[标准层 Parquet]
    STD --> BOOK[订单簿与缺口]
    STD --> Q[质量报告]
  end
  subgraph P[replay 进程 · 无网络 无密钥]
    STD --> VIS[可见性查询]
    BOOK --> VIS
    VIS --> FEAT[特征] --> MODEL[概率] --> STRAT[策略]
    STRAT --> RISK[风控与 OMS] --> SIM[撮合] --> LED[(账本 SQLite)]
  end
  LED --> REP[报告 · 只读]
  Q --> REP
  GW[trading gateway · G6 才引入 · 独立密钥与账户]:::off
  RISK -.授权后.-> GW
  classDef off stroke-dasharray:5 5
```

| 进程 | 网络 | 密钥 | 可写 |
|---|---|---|---|
| recorder | 仅白名单主机的 `GET` 与行情 WebSocket | 仅 `read` scope | 原始段、检查点库 |
| builder | 无 | 无 | 标准层、质量报告 |
| replay | 无 | 无 | 账本、运行清单 |
| report | 无 | 无 | 报告目录 |
| gateway（G6） | 交易主机 | 独立密钥，独立白名单 | OMS 事件 |

策略只接收四个参数：时钟、可见状态、账户视图、参数。它拿不到数据库连接、网络对象或文件路径。隔离由进程边界和依赖检查保证，不依靠约定。

## 3. 模块合同

| 模块 | 输入 → 输出 | 失败时 |
|---|---|---|
| `catalog` | series、event、market → 带版本的合约定义 | 缺必需字段或规则指纹变化：该品种停止供策略使用，继续录原始数据 |
| `ingest` | REST 页、WS 帧 → 原始段、清单、缺口 | 写盘失败即停采并告警，不丢弃后继续 |
| `book` | 快照、增量 → 深度、状态、时效 | 序号断档：该订阅下全部市场立即失效，等新快照 |
| `external` | 预报、观测、指数 → 带版本的事实 | 映射或时区不明：标 `V3`，只供探索 |
| `visibility` | (实体, 决策时刻) → 当时可见的最新版本与证据 ID | 超龄或未知：返回缺失与原因，不回填 |
| `features` / `models` | 可见事实 → 特征、概率、区间、版本号 | 标签字段在类型上不可达 |
| `strategy` | 时钟、可见状态、账户 → 意图或放弃原因 | 异常按放弃处理并留痕 |
| `risk_oms` | 意图 → 批准、缩量、拒绝 → 订单事件 | 先预留再发送；状态未知不释放预留 |
| `sim` | 订单事件、市场路径 → 成交与回报 | 盘口无效区间不成交 |
| `ledger` | 成交、费用、结算、调整 → 分录、权益 | 恒等式不成立即终止该次运行 |
| `report` | 只读视图 → 报告 | 任一数字须能反查到分录与原始证据 |

## 4. 目标代码分层

G1 起按下列结构建立，本 PR 不含业务实现。

```text
src/kqr/
  core/        定点数、时间、ID、信封
  catalog/     合约版本、规则指纹
  ingest/      REST、WS、段文件、检查点
  external/    weather/、index/
  standard/    建簿、去重、可见性
  sim/         事件排序、撮合、费用
  ledger/      分录、恒等式、结算
  research/    实验登记、评估
  report/
tests/         仅合成夹具
```

依赖方向单向：`core ← catalog ← ingest`，`core ← standard ← sim ← ledger ← research`。`ingest` 不得被 `sim`、`research` 导入，由测试强制。

## 5. 存储

| 用途 | 选择 | 说明 |
|---|---|---|
| 原始层落盘 | 追加写段文件（一行一帧的 JSON 文本） | 能容忍进程被杀，尾行残缺可识别 |
| 原始层归档与标准层 | 不可变 Parquet，按来源、日期、小时分区 | 市场作列，不作分区，避免小文件 |
| 研究查询 | DuckDB，只读打开 | 不承担事务 |
| 检查点、清单、账本、订单、实验登记 | SQLite（WAL），单写进程 | 出现第二个写者时再评估 PostgreSQL |

段文件的提交顺序固定：写入 → `fsync` → 封段并计算 SHA-256 → 清单事务写入 SQLite → 推进检查点。

**持久化边界是 `fsync` 返回的那一刻。** 重启后的保证按数据能否重取分开：

| 对象 | 重启后的保证 | 做法 |
|---|---|---|
| 已 `fsync` 的完整记录 | 不丢 | 以段文件为准，SQLite 清单可由段文件重建 |
| 已落盘但未进清单的孤段 | 幂等接管 | 启动时扫描目录，截去残缺尾行后封成新段，原文件保留；以段摘要为键写清单，重复执行结果不变 |
| REST 数据 | 可重取 | 从上一个已提交检查点重放，标准层去重 |
| 已收到但未 `fsync` 的实时帧，以及停机期间的帧 | **可能永久缺失，不可补回** | 显式记为失效区间，不声称恢复 |

新快照只恢复当前状态，不恢复中间路径。失效区间从该订阅**最后一个已提交且序号连续的帧**开始；在此之前，安静市场也由订阅级序号证明连续。每个市场各自等到自己的新快照才恢复 `valid`，一个市场收到快照不能替另一个市场解除失效。缺口始终留在覆盖率分母。

`fsync` 间隔决定被杀时的最大损失，作为配置写入清单，G1 按实测选定。

## 6. 部署与环境

- 单机 Linux，Python 3.13，依赖固定版本并附哈希。
- 真实数据只存在于所有者控制的机器。仓库、CI、PR 只用合成夹具。
- 当前云端开发容器的出网代理不支持 WebSocket 升级，且磁盘会被回收。因此连续 24 小时试录**不能**在开发容器里完成，需要所有者提供一台常驻机器，见 [RISKS.md](../RISKS.md) R-01。
- 备份：封段后的原始段与 SQLite 在线备份复制到第二块存储。G1 验收包含一次从备份重建的演练。

## 7. 执行隔离（G6 前置约束）

1. recorder 的认证模式采用**允许清单**：启动时经 `GET /api_keys` 取得自身密钥的 scope，集合必须恰为 `{read}`，否则拒绝认证启动。规则见下表。
2. HTTP 客户端只暴露 `get`，主机白名单写在代码里。**不跟随任何重定向**，3xx 一律报错，因此签名头不会被转发到其他源。WebSocket 库默认会跟随重定向，跨源时只剥离 `Authorization` 与 `Cookie`，不识别 `KALSHI-ACCESS-*`，所以同样必须关闭。签名只为白名单主机生成。
3. `read` 权限也能读到余额、仓位与订单，所以客户端另有公开路径白名单，其余路径一律拒绝。`/api_keys` 只用于启动判定，响应不返回给调用方，也不落盘。运行时约束以前两条为准。CI 对 `src/` 的正则扫描只是辅助，不能单独证明只读。
4. 生产、Demo、纸面、回放是四个不同的环境值，写入每条记录。环境缺失时报错，不默认到生产。
5. 账户白名单、环境授权、限额三者缺一，资金风险额度为零。
6. 超时后先按 `client_order_id` 查证，再决定是否重发；不换号重发。撤单请求不释放预留。
7. `client_order_id` 的唯一性按交易分片生效，因此本地唯一键为 `(环境, exchange_index, client_order_id)`。

### 密钥 scope 判定

官方把 `write` 细分为独立子权限，且子权限可以单独授予，所以只查找 `write` 会漏掉 `write::trade`（[依据](https://docs.kalshi.com/getting_started/api_keys.md)）。

| scope 集合 | 认证启动 |
|---|---|
| `{read}` | 允许 |
| `{read, write}`、`{read, write::trade}`、`{write::transfer}`，或含任何其他 `write::*` | 拒绝 |
| `{read, read::portfolio_balance}` | 拒绝，录制不需要，要求重建最小密钥 |
| `{read::portfolio_balance}` | 拒绝，缺 `read` |
| 含未知 scope | 拒绝 |
| 接口失败、找不到自身密钥、返回不完整 | 拒绝，视为无可信证明 |
| 未配置密钥 | 不认证，以公开模式运行，只采 REST 公开数据 |

拒绝认证启动时不自动退回公开模式，须由操作者显式选择，避免误以为正在录制 L2。
