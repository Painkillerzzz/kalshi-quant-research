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

外来 JSON 的对象与数组嵌套至多 100 层，更深的按坏记录处理：目录页整页拒绝并留下引用，已落盘的原始段不受影响。录制端查询目录时遇到这种响应按查询失败处理，原文不落盘。真实响应不到 10 层。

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
| `published_at` | 来源声明的发布时间，可为空，不参与可见性计算 |
| `complete_at` | 最后一个必需输入变为可读的时刻，未知时为空 |
| `retrieval_mode` | `forward` 前向录制，`backfill` 历史回补 |
| `received_at` | 前向录制的本机收到时刻；回补记录为空 |
| `backfilled_at` | 回补的实际下载时刻；前向记录为空，不参与可见性计算 |
| `publication_evidence` | 发布证据的种类、引用与保守延迟，V2 必填 |
| `processed_at` | 本机处理完成时刻 |
| `available_at` | 可供策略使用的时刻，见第 4 节 |
| `visibility_tier` | `V1`、`V2`、`V3` |
| `ingest_seq` | 单调采集序号，与 `recorder_instance_id` 一起唯一标识**一次观测** |
| `recorder_instance_id` | 录制进程每次启动生成的 UUID |
| `connection_instance_id` | 每次建立连接生成的 UUID，跨进程、跨重启、跨并发连接唯一；REST 记录为空 |
| `sid`、`source_seq` | 订阅与源序号，只在同一 `connection_instance_id` 内有意义，REST 记录为空 |
| `raw_sha256`、`raw_ref` | 原文摘要与段内位置。摘要标识**内容**，不标识观测 |
| `quality_flags` | 质量标志集合 |

时间统一为 UTC 纳秒整数，另存源精度与源时区。缺失的源时间记空值，不用接收时间顶替。

## 4. 可见性

| 档 | 条件 | `available_at` | 用途 |
|---|---|---|---|
| V1 实测 | 前向录制，本机时钟受监控 | `max(complete_at, received_at, processed_at)`，`complete_at` 为空时省去首项 | 认证 |
| V2 可证 | 历史回补，且有可核验的**可读**时间证据 | `complete_at + 保守延迟`，延迟大于零 | 认证，单列报告 |
| V3 未知 | 其余全部 | 空 | 仅探索，查询默认不返回 |

`complete_at` 是该事实**最后一个必需输入**变为可读的时刻。单文件事实即该文件；多文件批次取全部必需文件的最大值，缺一个则整批不可用。

必需输入由**批次清单**（`batch_plan`）规定。清单在取数之前写入段文件，绑定环境、来源、模型、预测范围、批次，以及每个输入的名称、路径、字节范围和格式，不从实际收到的文件推断。判定规则：

- 对象的环境、来源、位置必须与清单一致，否则隔离；两个输入不能指向同一对象的同一范围。内容摘要相同的两个独立对象是合法的。
- 长度与声明不符或格式残缺视为未收到。GRIB2 逐条核对报文头尾与声明长度，不解码内容。
- 一个对象可拆成多个字节范围。各分段的版本号、ETag、总长度按**对象路径**比较，且必须有相同的版本号或强 ETag 才算同一版本；`Last-Modified` 只到秒，不能作证；空白值、S3 的字面版本 `null`、弱标签和不合语法的标签同样不能，但原始头照存。不同路径不要求共享 ETag。分段须给足请求的范围，长度不够即使与 `Content-Length` 相符也视为残缺。
- 齐套之前，任一输入的内容或对象标识（版本、ETag、`Last-Modified`）变过，就无法证明各文件属于同一版本，整批保持不可用。
- 齐套之后的变化只提示，不回写原结论。同一批次以最早写入的清单为准，按其他清单取得的观测列为拒绝。清单索引随段登记，由段文件即可重建，不依赖检查点。
- `complete_at` 为空时省去首项的规则只适用于单帧，不适用于多文件批次。

V2 不使用 V1 公式：回补的下载时间必然晚于历史决策，套用最大值会让所有样本不可见；反过来，把下载时间改写成历史时刻则是伪造。因此下载时间只存 `backfilled_at`。

**可接受的 V2 证据**：来源的发布日志或发布通知；独立第三方当时收到该对象的记录。

**不足以单独支持 V2**：

- 对象存储的 `Last-Modified`。分段上传时它是[发起时间](https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingMetadata.html)，完整对象要到[上传完成](https://docs.aws.amazon.com/AmazonS3/latest/userguide/mpuoverview.html)后才可读。
- 报告正文或接口中的签发时间。它说明内容何时签发，不说明接口何时可取。
- 模型初始化时间，以及按典型时延推算的发布时间。

这些值可以保存，档位仍为 V3。

查询接口只有一种：`as_of(entity, decision_time_ns, max_age_ns=…, min_tier=…)`，返回 `Answer`：值、证据 ID，或缺失原因（`not_yet_available`、`stale`、`conflict`、`invalid_book`、`needs_mapping`、`unsupported`）。实现与类型在 `src/kqr/core/visibility.py`，合约、外部数据与盘口共用。

答案连同缺失原因只由 `available_at ≤ decision_time` 的事实决定。因此“以后才会有”“从来没有”“只有 V3”一律返回 `not_yet_available`：若分别说明，原因本身就会泄露未来。V3 不能按时点查询，只能经审计入口 `unproven` 列出。

以下字段永不通过该接口返回，存放在单独的标签表：`result`、`expiration_value`、`settlement_value`、`settlement_ts`、最终 `volume`、最终 `open_interest`，以及回补得到的最终定义。

**不得回填的已知实例**：KXBTC15M 的 `floor_strike` 在开盘前不存在，规则文本只给出两个时间窗。历史接口返回的市场对象已带有该值。若把它当作创建时已知，就构成未来信息。

## 5. 去重与冲突

| 数据 | 键 | 同键不同内容 |
|---|---|---|
| 任一观测 | `(recorder_instance_id, ingest_seq)` | 不可能，由单写者保证 |
| 原始帧 | `(source, environment, connection_instance_id, sid, source_seq)` | 冲突表，该订阅失效 |
| 逐笔事实 | `(venue, environment, trade_id)`，与传输方式无关 | 整笔隔离，不进事实表，全部证据进冲突表，阻断相关市场认证 |
| 逐笔证据 | `(逐笔事实键, raw_sha256, raw_ref)` | — |
| 合约定义版本 | `(environment, ticker, definition_sha256)` | 不可能，内容即键 |
| 合约观测 | `(environment, ticker, observed_at, ingest_seq)` | 正常，按时间追加 |
| 外部数据 | `(entity, valid_time, run_id, revision)` | 冲突表 |

**从原始记录到成交事实只有一条路径**：已封段 → 帧判定 → 逐笔解析 → 按 `trade_id` 归并。同帧键不同内容时，两帧都进冲突表并标记该订阅，对任何成交既不能认证也不能否决；独立的 REST 证据或其他正常帧仍可单独认证。结果与读入顺序无关。

帧判定同样先于盘口、生命周期等一切改变状态的分支。原样重复送达的帧忽略；相互冲突的判定消息不能关闭市场，其后的空簿记为 `gap`，原因 `close_unproven`，直到出现深度、增量或一条无冲突的判定消息。

REST 与文件没有源序号，不套用 WS 的键。同样的字节前向收到一次、回补一次，是两次观测、两档可见性，内容只存一份，业务事实只计一次。

绝不按价格、数量、时间去重。

**连接命名空间。** 两条连接都从 `sid=1`、`source_seq=1` 开始是常态，不构成重复。旧连接的迟到帧带旧的 `connection_instance_id`，只写入原始层与隔离表，不进入当前簿。冗余连接之间可以用 `(market, clock, 同 clock 内次序)` 做**对齐比较**，但不据此删除任何一条原始帧。

**REST 与 WS 的同一笔成交。** 两条原始证据都保留，标准层只计一次。比较内容时只比市场、`price`、`count`、`taker_outcome_side`、`is_block_trade`，时间统一截到毫秒，因为两种传输的时间精度不同。

## 6. 合约：定义、模板、观测

三个概念分开保存，互不代替。

| 对象 | 内容 | 何时新增 | 需要人工审批 |
|---|---|---|---|
| 定义版本 `contract_versions` | 某一时刻的完整定义，含时间、行权、网格、分片等动态字段 | 任一定义字段变化 | 否 |
| 规则模板 `rule_templates` | 去掉动态值后的规则含义：规范化规则文本、结算源与优先级、站点或指数、观测窗、比较方式、支付方式 | 规则含义变化 | **是** |
| 观测 `contract_observations` | 何时看到该 ticker 处于哪个定义版本 | 每次内容变化，另加周期性确认 | 否 |

### 定义版本

必填：`environment`、`ticker`、`event_ticker`、`series_ticker`、`exchange_index`、`market_type`、`strike_type`、`strike_status`（`pending` / `known`）、`floor_strike_raw`、`cap_strike_raw`、`strike_unit`、`open_time`、`close_time`、`can_close_early`、`latest_expiration_time`、`settlement_timer_seconds`、`price_ranges`、`count_step_e2`、`fee_version_id`、`template_fingerprint`、`terms_url`、`terms_sha256`。

`definition_sha256` 是上述字段规范化 JSON 的摘要。规范化规则全项目只有一处（`src/kqr/core/canonical.py`）：键排序，数字转为无多余零的十进制文本，空值与缺失等同。报价、量、持仓、状态是**易变**字段，结果与结算值是**标签**字段，两类都不参与。

同一 ticker 可以先后有多个定义版本，也可以回到旧版本。回到旧版本时不新增定义，只追加一条观测。

### 规则模板

`template_fingerprint` 是模板字段的摘要。规范化只替换**能在结构化字段中找到对应值**的日期、时间与行权数字，替换后仍残留的数字原样保留。因此未知的规则改动会产生新指纹，宁可多审一次，不会被悄悄抹平。

审批以 `(environment, series_ticker, template_fingerprint)` 为单位：

- 正常换期：动态值不同，模板相同，自动沿用已审批的映射。
- 规则文本不变而条款文件摘要变化：定义换版，状态同为 `needs_mapping`，复核新条款后才恢复。
- 结算源、站点、观测窗、比较方式变化：新指纹，状态为 `needs_mapping`，审批前该品种不供策略使用，原始数据照录。
- 各系列单独审批。不把一个城市的切换日期套到其他城市。
- 市场所属系列取自行内 `event_ticker` 的前缀，并须与该页请求的 `series_ticker` 一致；不一致（`series_mismatch`）或没有前缀（`series_unproven`）时只隔离该行：不靠请求补齐，不改变已知定义、映射与费率，也不算看到市场。
- `event_ticker` 整个缺失、为空或不是文字时另作处理：若来自最新的现行页，按缺必需字段从看到时停用该市场；过期页与历史页不影响现行定义。
- 前缀只是命名惯例，不足以放行。已批准的映射还须等到收到独立给出 `series_ticker` 的事件记录（`/events` 或 `event_lifecycle` 帧）才可用，此前为 `not_yet_available`，`detail` 为 `event_series`；事件记录称属其他系列时为 `conflict`。
- `event_lifecycle` 帧须带整数 `sid` 与 `seq` 才能作证。同一帧键内容不同时，双方所述事件都从看到矛盾起为 `conflict`（`event_series`），此后只有目录页能证明所属，其他帧不能；已有目录页证明的不受影响。相同内容重复收到不算新观测，不同订阅的同号帧互不相干。

### 按时点查询

`contract_as_of(ticker, t)` 取 `available_at ≤ t` 的最后一条观测所指的定义。历史回补只能得到最终定义，这种观测为 V3，不能回答开盘前的状态。

### 规则变更的时间线

`history(environment, ticker)` 逐字段列出现行来源（V1）给出的各段取值，按来源时刻重建，供模拟交易所一侧确定规则何时改变。它含事后信息，策略只能用 `contract_as_of`；合约本身与映射状态也只从 `contract_as_of` 取，时间线不代表映射获批。

- 各字段分别取证，不给整版合约一个时刻：目录页与帧拼成的一版里，各字段的变更时刻不同。
- 变更发生在 `(after_ns, by_ns + precision_ns)` 内。`by_ns` 是来源最早给出新值的时刻，不含精度；`after_ns` 是来源最近一次仍给出旧值的时刻。首段也列出，其 `after_ns` 为空。
- 帧的时刻取 `sending_ts_ms`，目录页取 `updated_time`。后者官方定义为最近一次非交易类元数据更新的时刻，所以只说明此刻各字段的取值，变更可能更早。
- 迟到而未用于当前定义的帧与目录页同样列入，来源不同的字段互不影响。
- `conflict`：两个不同取值的时刻范围相交，先后不可证；或同一帧键、同一更新时刻的目录页内容不同，各方作废，该市场各字段从最早一方起都未知。是否矛盾只看出处，与收到次序及其间收到什么无关，同一页里重复的市场行也照此核对。完全相同的重送不算矛盾。直到下一段的 `by_ns` 都不得沿用旧值。
- `undated`：出现过没有来源时刻的不同取值，不以收到时刻代替；该字段不可认证。
- `unsupported`：来源给出的值读不出或类型不符，包括必需字段缺失或为 `null`。各字段的读法逐一列在 `contracts.py` 的 `FIELDS`。
- `value` 与 `reason` 同为空是合法空值，只见于 `strike_type`、`floor_strike`、`cap_strike`、`early_close_condition`：官方接口把它们的空值省去不写，缺字段与 `null` 同义。
- `conflict` 的 `evidence_id` 与 `related_evidence` 合起来是所涉的全部证据，含重送的各份；前者是其中最先收到的。同一页内自相矛盾时只有这一页。
- 帧的发出时刻与变更在交易所真正生效之间的间隔没有实测。

### 某时刻已知的全部市场

`roster_as_of(environment, series, t, max_listing_age_ns=)` 列出该系列在 `t` 已知的全部市场，供评估独立恢复预测全集。只用 `t` 已收到的现行目录页、帧与事件记录，历史目录不在此列。

- 成员只进不出。映射未批准、有争议、读不出、归属不可证的市场照样列出，`reason` 与 `contract_as_of` 当时的原因相同；归属不可证时为 `unsupported`，`detail` 为 `series_mismatch` 或 `series_unproven`。已收盘的也在内，由使用方按 `close_time_ns` 取舍。
- `close_time_ns` 是当时所知的收盘时刻，与可交易的定义分开，不论映射是否获批。来源有目录页、事件内嵌的市场与收盘变更帧。每份说法按来源时刻的精度范围排序，能证明更早的作废，其余须一致；分不清先后而不一致、读不出、或同一出处自相矛盾时为空，不能当作已收盘排除。没有写明来源时刻的只知道不晚于收到。`close_evidence_ids` 是所据或相争的证据。
- 事件目录或事件帧提到、但还没有见到市场的事件列在 `events_without_markets`。
- 事件记录内嵌的市场（`with_nested_markets`）也是成员线索，逐项取用，读不出的一项不连累其余。它不产生定义，不批准映射，也不证明目录走完。要求了内嵌而事件缺 `markets` 或为 `null`，算读不出，不算没有市场。
- `complete` 为真须同时满足：最近一次走完的目录在龄期内；起点之前已知的市场要么在列，要么可证已收盘；其后没有读不出的内嵌市场。证明已收盘的是当时所知的收盘时刻已过，或收到未作废的判定、结算帧。
- 一次目录走完，指按系列查询、至多以收盘时刻为下限且下限不晚于查询时刻，从首页逐页接到空游标，末页在 `t` 之前收到。中途有读不出的页、游标接不上或重复、首页首条重现、整页没有新市场、或下一页在上一页收到之前就已发出，都作废重来，不跨过失败接续。部分重叠是合法的。只有带同一 `run_id` 的重取算续传，重取的页须仍含原页首条，与采集器同一条件，否则整条作废。
- `listed_at_ns` 是这次查询的起点，其后新增的市场不在保证之内。其后的失败列在 `last_failure`，不影响它，也不刷新其龄期。
- `complete` 为假时的 `reason`：`not_yet_available`（`never_listed` 从未查询，`listing_incomplete` 没有一次走完）；`stale`（起点早于龄期上限）；`conflict`（`missing` 为已知未收盘而不在列，`unresolved` 为不在列又不能证明已收盘）；`unsupported`（事件内嵌的市场读不出，直到下一次走完的目录）。
- 没有 `run_id` 的录制数据，同一秒内参数相同的两次查询若首页都留存，只能靠游标区分；首页根本没有落盘的查询无从得知。
- 剩余假设：官方说明目录响应有数秒缓存；翻页途中改了收盘时间的市场可能被跳过。`pages` 给出页数，只有一页时没有后一种风险。
- 录制器在目录没有变化时不另存原页，写 `discovery_checked`。它所沿用的原页本身是一次走完的目录、且市场集合的摘要与之相符，才等于又走完一次，起点推进到该次请求；对不上的记入 `last_failure`，不推进。`terms_sha256` 与 `kept_terms_sha256` 不同时名单仍有效，只说明有定义字段已变而尚未留存。留痕只与同一录制进程、同一系列写下的原页核对；`pages` 是本轮页数，沿用的原页份数见 `evidence_ids`。`discovery_failed` 与 `discovery_skipped` 列为失败。没有这些留痕的早期数据，起点较早时分不清没有变化与没有查到，一律按龄期上限判断。
- 因积压跳过目录的时段记在 `open_gaps`，须由同一进程先写下对得上原页的 `discovery_checked`、再写 `discovery_skipped` 的 `ended` 才算闭合；缺任何一条都仍然开着，`complete` 为假（`discovery_gap_open`）。进程重启后，新进程重新走完一次目录，名单即可恢复完整，但旧时段仍留在 `open_gaps`，其间上市又下市的市场可能从未见到，不得当作有覆盖。
- 名单只说明当时查到了哪些市场。`ended` 也不表示行情已恢复：是否在录，只看该市场自己的连接与盘口记录。

## 7. 费率版本

`scope`（系列或事件）、`fee_type`、`multiplier`（十进制字符串）、`taker_coefficient`、`maker_coefficient`、`effective_from`、`effective_to`、`rounding_rule`、`account_precision_e6`、`evidence_url`、`status ∈ {verified, scenario}`。

事件覆盖优先于系列。`status=scenario` 的区间可以跑，不得认证。

## 8. 表

| 层 | 表 |
|---|---|
| 原始 | `raw_segments`（清单）、段文件 |
| 标准 | `contract_versions`、`rule_templates`、`contract_observations`、`fee_versions`、`book_snapshots`、`book_deltas`、`trades_public`、`trade_evidence`、`candles`、`lifecycle_events`、`external_facts`、`entity_mappings`、`conflicts`、`quarantine`、`quality_intervals` |
| 标签 | `settlements`、`settlement_corrections` |
| 研究 | `feature_values`、`predictions`、`intents`、`risk_decisions`、`orders`、`fills`、`ledger_entries`、`equity`、`run_manifests`、`experiments` |

标签表由 `src/kqr/catalog/settlements.py` 建立，`known_at` 返回某一刻为止收到的最后一条，只供记账、训练与评估，不经 `as_of`，不得进入策略特征。

- 结果、最终值与结算时刻先后到达，各自从收到时起可知。补全缺项不算更正；任一项改变时 `revision` 加一，此前的行不变，更正即同一合约的后续修订。
- 结果被撤回、同一帧键内容矛盾、内容无法辨认时，新增一条带 `reason` 的修订，其结果为空，直到再次收到有效结果。
- 历史接口回补的为 V3，没有可知时刻，只经 `unproven` 列出；其结算时刻是来源所述，不是我方所知。
- 新旧按来源时刻比较。目录页显示尚无结果、撤回与更正都会否定更早的内容，迟到的旧内容只进审计，不能使旧结果复活或改回旧值。
- 同一帧键同一内容只算一次，重送只进审计。来源时刻相同而内容不同时，同一条订阅按序号定先后；分不清先后的一律停用，直到更晚的目录页。没有发出时刻的帧，只有同一条订阅中更大的序号能证明自己较新。目录页显示过尚无结果，或有过撤回、更正之后，不能这样证明的帧既不能使结果生效，也不能补充字段；能证明的照常采用。
- 市场结算时刻不能证明某个账户已到账，账本仍须对账。

私有成交 `fills` 与公开逐笔 `trades_public` 是两张表，没有联合视图。

## 9. 清单

每个段：来源、请求范围、游标链、当次 cutoff、行数、首末时刻、SHA-256、失败区间、代码版本、配置摘要。每次运行：输入段摘要集合、参数、随机种子、同刻排序规则、延迟模型、代码版本。相同清单必须得到逐字节相同的账本。

## 10. 质量区间

区间按纳秒严格守恒。计划时段来自目录与日历，不从收到的数据推断；计划内但从未订阅的市场全程为 `gap`。

- `ws_open` 带 `subscription_id`，标识逻辑订阅，录制器重启后不变。标识相同的新连接取代旧连接，旧连接此后的帧只留证，不延长有效时段；标识不同即声明为冗余订阅。
- 录制器必须显式给出标识。多路录制经 `record_all` 启动，标识重复即拒绝；同一采集目录内，标识正在使用时第二路也无法启动。任一路停采时立即告警（默认写标准错误，可传入 `on_stop`），不等其余各路结束。
- 任一方没有标识时无法判定，只要市场有交集就按取代处理。被取代后仍有帧到达的连接列入报告的 `late_connections`，写明帧数与原因 `same_subscription` 或 `identity_undeclared`。后到帧本身不能证明旧连接仍有效。
- 并行订阅各自建簿、各自判定，不拼接增量。同一市场任一订阅能独立证明有效即为有效；任一订阅证明收盘后，该市场即为 `not_open`。
- 流内快照有自己的序号。它给出新基准，与按序处理到该快照之前的本地簿比较。不一致说明上一份快照以来某处已经出错，但不能定位是哪一秒，因此整段记为 `gap`，原因 `snapshot_mismatch`；原始增量不改动，差异列入 `snapshot_differences`，其后以新快照为准。只适用于实时模式，聚合模式（`update_interval_ms` 非零）不比较。
- 有深度的簿突然收到空快照，可能是判定后被移出订阅。此后其他市场的帧、快照请求本身都不能证明该市场仍在订阅中，记为 `gap`，原因 `empty_unexplained`，留在分母：
  - 没有说明时，从上一份快照起整段不计有效。重新订阅后第一份快照为空、而断开前有深度，同样处理。
  - 随后收到判定：清空之前有效，清空至获知之间仍是缺口，获知之后为 `not_open`。两个时刻列入 `explained_closes`，不把事后判定提前。
  - 随后在连续序号上收到本市场的合法增量：证明这一段连续序列内一直在订阅中，自该段的空快照起恢复有效，清空之前按不一致处理。清空后断过号或断过线的，最早只到重新建簿的空快照，之前仍是缺口与等待快照。恢复的区间引用该段的基准快照；最初清空、基准快照与证实它的增量及各自时刻列入 `explained_resumptions`，在 `known_at_ns` 之前不能当作已知。凡解释到本报告时段的都列出，因此获知时刻可能晚于报告结束，相邻报告也可能同列一条。非法增量不恢复任何时段。
  - 一开始就为空，或由增量逐档减到零，都是正常空簿。判定消息自身相互冲突时仍按 `close_unproven` 处理。
- 快照先核对形状：每侧须为数组，每档须为恰有两项的数组，价量须为普通十进制文本。缺字段等于空侧，`null`、`false`、`0`、空文本、对象都不是。没有合法市场名（含空白）的盘口帧无法归属，整个订阅重新建簿。
- 报告时段之前的记录按原始接收时刻推进状态，只在输出区间时裁到时段内。同一条恢复或收盘在任何窗口中给出的时刻都相同。
- 快照、增量与 REST 盘口共用一条档位规则：方向只有 `yes` 与 `no`，价量为文本，价格严格介于 0 与 1 之间，快照不含零档或重复档。不合格的帧隔离留证，该市场自上一可信时刻起为缺口，等待新快照，其他市场不受影响；连市场名都无法辨认时整个订阅重新建簿。最小变动价位的核对属于 G2
- 快照请求、核对结果、差异、抽检与迟到帧的计数，一律按收到时刻归入 `[start, end)`；时段之前的记录只用来建立状态。
- REST 抽检没有序号，与“请求发出到收到”两端各放宽 2 秒的时间窗内出现过的每个本地簿比较，任一相同即一致。结论在全部记录处理完后按最终区间判定：窗内任一刻后来被撤销、或与损坏段相交，都记 `incomparable`；另一路独立可信时采用该路结论。抽检只计数、列差异，不影响区间。
- 重复与冲突帧按市场、按收到时刻所在的小时列入 `frame_anomalies`，只列非零的小时：原样重送只计后到的各份，同键异内容则各份都计。计划之外的市场列入 `other_frame_anomalies`，缺少市场名与空市场名合并在空串键下。
- 损坏段覆盖的时段，直到下一条已封记录为止，记为 `gap`，原因 `damaged_segment`；范围未知时整个报告时段不可认证。
- 最后一个连续帧之后没有证据的时段原因为 `unproven_tail`，单列但留在分母。
- 原因不在已知清单中的失效计为未知缺口。覆盖率以百万分之一为单位向下取整。

对每个计划订阅的市场，时间轴被分成互斥且完备的区间：

| 状态 | 含义 | 计入分母 |
|---|---|---|
| `valid` | 簿可重建 | 是 |
| `gap` | 断号、断线、溢出、未知缺口 | 是 |
| `resync` | 已断，等待快照 | 是 |
| `maintenance` | 公告维护或交易暂停 | 单列 |
| `not_open` | 未开盘或已收盘 | 否 |

覆盖率为 `valid / (valid + gap + resync)`，同时报告分子与分母秒数。安静盘口属于 `valid`，前提是所在订阅的序号连续。`gap` 指没有可用连接或连续性已断，`resync` 指已重新订阅但本市场尚未收到新快照。二者起点是最后可证明连续点，见 [architecture.md](architecture.md) 第 5 节。持仓期间的 `gap` 保留仓位与风险，不删除样本。
