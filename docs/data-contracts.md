# 数据合同

机器可读版本在 [`contracts/`](../contracts/)，合成样例在 [`research/examples/`](../research/examples/)，由 `python tools/check_g0.py` 校验。

## 1. 数值

一律整数定点，禁止二进制浮点进入价格、数量、金额。

| 量 | 单位 | 列名后缀 | 理由 |
|---|---|---|---|
| 价格 | 0.0001 美元 | `_e4` | 协议上限 4 位小数 |
| 数量 | 0.01 张 | `_e2` | 协议上限 2 位小数 |
| 金额 | 0.000001 美元 | `_e6` | 价格 × 数量恰好落在此精度，无舍入 |

原字符串与换算值同时保存。不能整除时进隔离表，不四舍五入。行权价可能是 JSON 数字，用十进制解析，保留原文。

## 2. 方向

全系统只有一套口径：YES 轴。

- `book_side=bid` 等价于做多 YES，`ask` 等价于做多 NO。
- 买 NO 于 `q` 等价于在 YES 轴 `1−q` 处卖出。
- 取补只在标准层做一次，结果列名为 `yes_price_e4`，同时保存 `source_price_scale ∈ {yes_leg, no_leg}`。下游没有取补函数可调用。

## 3. 公共信封

每条记录都有：

| 字段 | 含义 |
|---|---|
| `source`、`environment`、`schema_version` | 来源、环境（`prod`/`demo`/`paper`/`synthetic`）、模式版本 |
| `entity_key` | 实体键，例如市场 ticker、站点加指标 |
| `event_time` | 来源声明的事件时间，可为空 |
| `published_at` | 来源发布时间，可为空，附 `published_basis` |
| `received_at` | 本机收到时刻 |
| `available_at` | 可供策略使用的时刻，见第 4 节 |
| `visibility_tier` | `V1`、`V2`、`V3` |
| `ingest_seq` | 单调采集序号 |
| `connection_epoch`、`sid`、`source_seq` | 连接代次、订阅、源序号，REST 记录为空 |
| `raw_sha256`、`raw_ref` | 原文摘要与段内位置 |
| `quality_flags` | 质量标志集合 |

时间统一为 UTC 纳秒整数，另存源精度与源时区。缺失的源时间记空值，不用接收时间顶替。

## 4. 可见性

```text
available_at = max(published_at, received_at, processed_at)
```

| 档 | 条件 | `available_at` | 用途 |
|---|---|---|---|
| V1 实测 | 前向录制，本机时钟受监控 | 按上式 | 认证 |
| V2 可证 | 历史回补，但有独立发布时间证据 | 发布时间 + 保守延迟，延迟写入清单 | 认证，单列报告 |
| V3 未知 | 无法证明当时是否已发布 | 空 | 仅探索，查询默认不返回 |

查询接口只有一种：`as_of(entity, decision_time, max_age, min_tier)`，返回值、证据 ID 或缺失原因（`not_yet_available`、`stale`、`unknown_visibility`、`invalid_book`）。

以下字段永不通过该接口返回，存放在单独的标签表：`result`、`expiration_value`、`settlement_value`、`settlement_ts`、最终 `volume`、最终 `open_interest`，以及回补得到的最终规则文本。

**不得回填的已知实例**：KXBTC15M 的 `floor_strike` 在开盘前不存在，规则文本只给出两个时间窗。历史接口返回的市场对象已带有该值。若把它当作创建时已知，就构成未来信息。

## 5. 去重与冲突

| 数据 | 键 | 同键不同内容 |
|---|---|---|
| 逐笔 | `(source, trade_id)` | 冲突表，阻断该市场认证 |
| 盘口增量 | `(connection_epoch, sid, source_seq)` | 冲突表，该订阅失效 |
| 冗余连接对齐 | `(market, clock, side, price, delta)` 加同 `clock` 内序号，仅实时模式 | 视为一侧缺失，触发快照 |
| 市场定义字段 | `(ticker, rule_fingerprint)` | 新版本，不覆盖 |
| 市场易变字段 | `(ticker, received_at)` | 正常，按观测追加 |
| 外部数据 | `(entity, valid_time, run_id, revision)` | 冲突表 |

绝不按价格、数量、时间去重。

市场字段分三类：**定义**（规则、行权、时间、网格、支付、结算源）、**易变**（报价、量、持仓、状态）、**标签**（结果、结算值）。只有定义字段参与指纹。

## 6. 合约版本

一个市场在生命周期内可有多个版本，每版记录首次与末次观测时刻。必填：

`ticker`、`event_ticker`、`series_ticker`、`exchange_index`、`market_type`、`strike_type`、`floor_strike_raw`、`cap_strike_raw`、`strike_unit`、`open_time`、`close_time`、`can_close_early`、`latest_expiration_time`、`settlement_timer_seconds`、`price_ranges`、`count_step_e2`、`payout_model`、`settlement_source`、`station_or_index`、`observation_window`、`fee_version_id`、`rule_fingerprint`、`terms_url`、`terms_sha256`。

`rule_fingerprint` 是定义字段规范化后的 SHA-256，规则文本先剔除日期与行权数字。结算源改变必然改变指纹。指纹首次出现时该品种进入 `needs_mapping`，人工确认映射后才供策略使用。

## 7. 费率版本

`scope`（系列或事件）、`fee_type`、`multiplier`（十进制字符串）、`taker_coefficient`、`maker_coefficient`、`effective_from`、`effective_to`、`rounding_rule`、`account_precision_e6`、`evidence_url`、`status ∈ {verified, scenario}`。

事件覆盖优先于系列。`status=scenario` 的区间可以跑，不得认证。

## 8. 表

| 层 | 表 |
|---|---|
| 原始 | `raw_segments`（清单）、段文件 |
| 标准 | `contract_versions`、`fee_versions`、`book_snapshots`、`book_deltas`、`trades_public`、`candles`、`lifecycle_events`、`external_facts`、`entity_mappings`、`conflicts`、`quarantine`、`quality_intervals` |
| 标签 | `settlements`、`settlement_corrections` |
| 研究 | `feature_values`、`predictions`、`intents`、`risk_decisions`、`orders`、`fills`、`ledger_entries`、`equity`、`run_manifests`、`experiments` |

私有成交 `fills` 与公开逐笔 `trades_public` 是两张表，没有联合视图。

## 9. 清单

每个段：来源、请求范围、游标链、当次 cutoff、行数、首末时刻、SHA-256、失败区间、代码版本、配置摘要。每次运行：输入段摘要集合、参数、随机种子、同刻排序规则、延迟模型、代码版本。相同清单必须得到逐字节相同的账本。

## 10. 质量区间

对每个计划订阅的市场，时间轴被分成互斥且完备的区间：

| 状态 | 含义 | 计入分母 |
|---|---|---|
| `valid` | 簿可重建 | 是 |
| `gap` | 断号、断线、溢出、未知缺口 | 是 |
| `resync` | 已断，等待快照 | 是 |
| `maintenance` | 公告维护或交易暂停 | 单列 |
| `not_open` | 未开盘或已收盘 | 否 |

覆盖率为 `valid / (valid + gap + resync)`，同时报告分子与分母秒数。安静盘口属于 `valid`。持仓期间的 `gap` 保留仓位与风险，不删除样本。
