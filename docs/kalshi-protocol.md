# Kalshi 协议冻结与能力矩阵

核验日期 2026-12-31，推送协议与变更记录于 2027-01-01 复核。状态分三档：**实测** 指本轮用公开接口得到响应；**文档** 指仅官方文档声明；**待验** 指需要账户或尚无依据。文档声明不等于账户可用。

## 1. 冻结版本

| 文件 | 版本 | SHA-256 |
|---|---|---|
| [openapi.yaml](https://docs.kalshi.com/openapi.yaml) | 3.43.0 | `efd8d725088823512738d16494c4a00421cccfc6a52f2c92c60b0fc82cd305ac` |
| [asyncapi.yaml](https://docs.kalshi.com/asyncapi.yaml) | 2.0.0 | `8e0c93f5ac5105402a8edc112d95338ef738453ca99f5af54319c24faf1cb189` |
| [changelog](https://docs.kalshi.com/changelog.md) | 含至 2027-01-14 的条目 | `dcac424339a6590994e6f9c76a1894d1df53a8d40fba144098386b422bab6ca7` |

协议每周更新。G1 起每日比对摘要，变化即产生告警与差异记录，不自动升级。官方 Python SDK 当前为 3.43.0，许可标记为 `LicenseRef-Proprietary`，且官方说明可能落后于协议，因此不作依赖，直接按协议实现最小只读客户端。

**2027-01-01 复核**：`asyncapi.yaml` 内容变了而版本号仍为 2.0.0（此前摘要 `17a59123…`，文件修改时间 2026-12-31 15:17 UTC），`openapi.yaml` 未变。没有旧文件，不能给出逐行差异，改为按新版逐项核对所用的部分：`orderbook_delta`、`trade`、`market_lifecycle_v2`、`cfbenchmarks_value` 与 `cfbenchmarks_value_5hz` 的订阅参数和必需字段，命令回复，错误码与断开规则。与现有录制和解析没有冲突，不需要改代码。变更记录中 2026-12-24 以后与推送有关的条目：

- 2027-01-07 起 `orderbook_delta.ts` 至多六位小数。本项目只用 `ts_ms`，不受影响。
- 价差市场的盘口快照补上零价与负价档。本项目录制的是二元合约，价格仍严格介于 0 与 1 之间。
- SBE 二进制格式新增微秒时刻。本项目用 JSON。

版本号不可靠，以后以摘要为准，并留存原件供比对。

**断开规则的依据**（2027-01-01 14:16 与 14:50 UTC 两次取得，摘要相同，可自行下载后用 `sha256sum` 重算）：

- `https://docs.kalshi.com/asyncapi.yaml` 第 73 至 75 行，`info.description` 的 Disconnects 一节，摘要即上表所列。文件随时会更新，届时摘要不再相同。
- 同一规则的网页版：[Quick Start: WebSockets](https://docs.kalshi.com/getting_started/quick_start_websockets.md) 的断开代码表，`1008` 一行。14:50 UTC 取得，SHA-256 前 12 位 `591b007db6f1`。连接说明页（websocket-connection）没有这一条。
- 旧文件没有留存，所以新旧差异的范围待核；上面只说明新版与本项目的用法没有冲突。

## 2. 主机与即将生效的断点

| 用途 | 主机 | 状态 |
|---|---|---|
| 生产读取 | `external-api-read.kalshi.com` | 实测 |
| 生产 WebSocket | `external-api-ws.kalshi.com` | 文档，需认证 |
| Demo WebSocket | `external-api-ws.demo.kalshi.co` | 文档，需认证 |
| 生产交易 | `external-api.kalshi.com` | 本项目 G6 前不访问 |
| Demo 读取 | `external-api-read.demo.kalshi.co` | 文档 |

**2027-01-14 03:00 ET 起，`external-api.kalshi.com` 停止接受 `GET`**，返回 `410 read_endpoint_moved`。Demo 已于 2026-12-28 切换。OpenAPI 的默认 server 仍是交易主机，按默认值生成的客户端届时会全部读取失败。本项目一律使用读取主机。（[依据](https://docs.kalshi.com/getting_started/api_environments.md)）

WebSocket 握手须带签名头。签名文本为毫秒时间戳、`GET`、`/trade-api/ws/v2` 直接相连，用 Ed25519，或 RSA-PSS（SHA-256，盐长 32）；与服务端时钟相差不得超过 30 秒。基础档每个用户至多 200 条并发连接。握手返回 429 时须退避。（[依据](https://docs.kalshi.com/getting_started/quick_start_websockets.md)）

## 3. 能力矩阵

| 能力 | 接口 | 认证 | 状态 | 降级 |
|---|---|---|---|---|
| 系列、事件、市场 | `/series`、`/events`、`/markets` | 否 | 实测 | — |
| 历史切点与历史市场 | `/historical/cutoff`、`/historical/markets` | 否 | 实测 | — |
| 逐笔 | `/markets/trades`、`/historical/trades` | 否 | 文档，G1 首日实测 | — |
| K 线 | `/series/{s}/markets/{t}/candlesticks`、`/historical/markets/{t}/candlesticks` | 否 | 文档，G1 首日实测 | 只够 A 级 |
| 盘口快照 | `/markets/{t}/orderbook` | 否 | 文档，G1 首日实测 | 只够 B 级 |
| 盘口增量 | WS `orderbook_delta` | 是 | 待验 | 无增量则无 C 级，不以轮询冒充 |
| 实时逐笔、生命周期 | WS `trade`、`market_lifecycle_v2` | 是 | 待验 | REST 轮询补发现，标明延迟 |
| BRTI 实时 | WS `cfbenchmarks_value` | 是 | 待验 | BTC 模型不认证 |
| BRTI 历史 | `/cfbenchmarks/history/values` | 是，另需账户 entitlement | 待验 | 同上 |
| 历史 L2 回放 | 官方文档未见 | — | 不存在 | 只能前向录制 |
| 系列费率变更 | `/series/fee_changes` | 否 | 实测 | 覆盖起点晚于部分历史，更早为情景 |
| 事件费率覆盖 | `/events/fee_changes` | 否 | 文档，仅返回尚未生效的变更 | 必须前向轮询留档，错过无法回补 |
| 余额、仓位、成交、结算 | `/portfolio/*` | 是 | 待验 | G6 |

密钥 scope 可只含 `read`（[依据](https://docs.kalshi.com/getting_started/api_keys.md)）。不指定 scope 时默认同时得到 `read` 与 `write`，所以创建时必须显式指定。

## 4. 必须编码进实现的语义

### 4.1 历史分层

- 切点有四个且互不相同：市场与 K 线按结算时间，成交按创建时间，订单按更新时间，仓位按整事件迁移。
- 实测发现，**结算早于 `market_settled_ts` 的市场仍会同时出现在实时接口**，与文档“只在历史接口提供”的表述不同。两侧必须都查并去重。
- 同一 ticker 在两侧返回的合约定义字段一致，但易变统计字段（`open_interest_fp`）可以不同。冲突判定因此要区分字段类别，见 [data-contracts.md](data-contracts.md) 第 5 节。
- 2026-12-17 起实时窗口从 60 天逐步缩短到 35 天，不能假设固定窗口。

### 4.2 分页

- 损坏的游标在 `/markets`、`/historical/markets`、`/markets/trades` 上会被**静默忽略并返回第一页**。实现须检测首条主键重现并中止，否则会无限循环。
- 游标原样传递；续传时重放最后一页再去重。
- `min_ts`、`max_ts` 用秒，毫秒会得到 400。

### 4.3 盘口

- REST 与 WS 默认口径都只有买盘：`no` 侧价格是 NO 价。`NO 买 0.37` 即 `YES 卖 0.63`。
- 订阅参数 `use_yes_price` 未来会改默认值再移除。本项目显式传 `true`，并把订阅参数写入每个连接的元数据，标准层按该元数据决定是否取补，绝不按价格猜测。
- 不存在的 ticker 也返回 `200` 与空盘口。空盘口必须配合目录状态解释。
- `seq` 属于订阅而非市场。每个连接只有一个 `orderbook_delta` 订阅，断号时**该订阅下所有市场**都失效。因此按系列拆到多个连接，缩小影响面。
- `clock` 会跳号，维护期还会下降，不能用来判断丢包；实时模式下可用于对齐冗余连接的同一市场。
- 只用实时模式（`update_interval_ms=0`）。聚合模式的 `clock` 可倒退，且不能跨连接去重。
- 市场判定结果后，服务端发送空快照并移出订阅。这不是流动性消失，标准层记为 `book_closed`。
- 恢复方式：`get_snapshot` 覆盖全部已订阅市场，或退订后重订。仅重复 `subscribe` 不会重发快照。
- 错误码 25（缓冲溢出）与 10 会结束订阅，按断档处理。
- 服务端主动断开：官方写明，一条消息在服务端收到 15 秒后仍在等待写入对方套接字，就以 `1008` 断开整个连接，原因文字为 `WebSocket server delivery exceeded 15 seconds`；套接字不再接受写入时同样断开。出处见第 1 节“断开规则的依据”。这是服务端的发送积压，不是本机停读的时长：本机停读时，消息还可以留在两端的套接字缓冲里，所以停读 15 秒不一定断开，反过来本机照常读取而网络变慢也可能断开。`1008` 是通用代码，单凭它不能判定原因，要看原因文字；没有记下文字的只能算推断。`1000` 不说明原因。断开之后不论原因，旧簿一律停止作证，新连接取得快照并且序号连续之后才恢复。

  | 情形 | 段内记录 | 结论 |
  |---|---|---|
  | 本机停读，服务端没有积压 | 有 `receive_paused` 的起止，没有 `ws_close` | 连接没断，其间的行情算晚到 |
  | 服务端写入受阻 | `ws_close` 为 `closed_1008`，`close_text` 为上述文字 | 官方所说的发送积压；是否因本机停读，再看此前有没有 `receive_paused` |
  | 同一代码，别的原因 | `closed_1008`，`close_text` 为其他文字或没有 | 不归为发送积压 |
- `get_snapshot` 本身占用订阅序号，因此安静市场用周期性快照证明连续，录制器默认每 60 秒请求一次，并与本地簿核对。
- 订阅确认与错误按命令 `id` 关联，并设期限。盘口确认带 `id` 时必须等于订阅命令，否则不安装 `sid`；不带 `id` 时仅在该连接尚无确认时接受。确认只生效一次，重复送达不重置序号；同一命令给出不同 `sid` 时该连接作废并重连。录制与重算共用此规则。盘口订阅超时、被拒或始终无快照时结束连接，有界退避后重连；配置类错误，或协议失败连续达到上限，则停采。其他频道失败只降级并留痕。
- `market_lifecycle_v2` 不支持市场过滤，须单独订阅。
- 连接有数据时可能长时间没有 Ping，不能据此判死。

### 4.4 逐笔

- 用 `taker_outcome_side` / `taker_book_side`，旧 `taker_side` 已弃用。
- `is_block_trade=true` 为场外大宗，不消耗公开盘口，排队与主动成交量估计必须剔除。
- 逐笔没有 `clock`，与增量只能靠 `ts_ms` 对齐。同毫秒的先后不可知，按歧义处理。

### 4.5 生命周期

- `initialized → active` 与 `active → closed` **没有事件**，要按时间自行推进。
- `inactive → active` 会撤销全部挂单。
- 收盘时间可提前，也可重新打开。
- 每周四 03:00–05:00 ET 例行维护，暂停交易并可能断线。这段时间单独归类，不计作数据缺口，也不从日历里删除。
- `/exchange/status` 只有 `200` 才可信；非 0 分片读取失败时也会显示 `false`，需复读确认。

### 4.6 交易分片

- 加密类在分片 2，天气在分片 0。每个分片的资金独立，订单不能跨片使用余额。**模拟账户要按分片分配现金**，否则会高估可用资金。

### 4.7 结算

- 标量结算时 YES 得结算值，NO 得 1 减该值。
- 支付字段的写法（2027-01-01 14:15 UTC 核对）：
  - REST：openapi.yaml 3.43.0（摘要同第 1 节）`components/schemas/Market/properties/settlement_value_dollars` 引用 `FixedPointDollars`，可为 null 或省略，为 YES/LONG 每份的支付；`FixedPointDollars` 写明响应至多 6 位小数。
  - WS：`market_lifecycle_v2` 的 `settlement_value` 为定点美元字符串，只举例 `"0.5000"`，没有写精度。所据 asyncapi.yaml 标 2.0.0，摘要 `8e0c93f5ac5105402a8edc112d95338ef738453ca99f5af54319c24faf1cb189`。
  - 实测：公开目录中收盘不晚于 2026-12-21 00:00 UTC 的已结算市场，KXBTC15M 3000 份、KXHIGHNY 204 份、KXHIGHCHI 198 份，全部是四位小数的字符串，没有缺失。只统计了写法。
  - 因此六位只是解析时的兼容边界，不说明可按六位报价，也不说明账户已到账。
- 简单 yes/no 结算无手续费，但入账仍可能产生精度舍入。
- 天气日最高温事件的 `collateral_return_type` 为 `MECNET`，实际账户可能提前返还互斥仓位的抵押。首版不建模，见 D-09。

## 5. 弃用项

| 弃用 | 改用 |
|---|---|
| `taker_side`、`action`、`side`、`is_yes` | `*_outcome_side`、`*_book_side` |
| 整分价格字段 | `*_dollars` 定点字符串 |
| 订单簿增量的 `ts` | `ts_ms` |
| 市场 `title`、`subtitle`、`no_sub_title` | `yes_sub_title`、`rules_primary` |
| 按 `price_level_structure` 名称判断网格 | 读取 `price_ranges` |

## 6. 使用限制

依据 [Developer Agreement](https://assets.kalshi.com/Kalshi-Developer-Agreement.pdf)：仅限会员为自身交易使用；不得向第三方分享接口数据（3.1）；不得用于监测服务可用性或性能（3.5）；重试须指数退避且有次数上限（4.3）。因此本仓库不发布采集样本、接口延迟统计或逐市场计数。
