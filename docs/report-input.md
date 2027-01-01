# 报告输入格式 `report-input/4`

看板与归因报告只读四份 JSON。格式由 [`src/kqr/report/inputs.py`](../src/kqr/report/inputs.py) 核对，字段集合须完全一致，可空字段显式写 `null`，不符即拒绝。缺一份时该页写“没有输入”，不显示零。

| 输入 | 产出方 | 内容 |
|---|---|---|
| `quality` | G1 `kqr.build` | 原样使用，先核对 `build_sha256` 与 `report_sha256` |
| `replay` | G4 回放 | 运行清单、证据等级区间、决策漏斗、可复现检查、排除的市场 |
| `model` | 研究评估 | 各模型在各切分上的分数、置信区间、分层、可靠性分箱、尝试次数 |
| `account` | G3 账本，订单与报价来自 OMS 和撮合 | 分录、订单、成交、结算、持仓估值、权益 |

## 版本

现行版本为 `report-input/4`，仍可读取 `/1` 至 `/3`，其他版本一律拒绝。旧文件先按旧格式核对，再转成新版副本，原对象不改，页面注明由哪一版转换与原件摘要。各版的词汇不得混用。

| 项 | `/1` | `/2` |
|---|---|---|
| 情景名 | `delay_x2`、`depth_half`、`adverse_tick` | `latency_x2`、`visible_size_half`、`worse_one_tick`，含义不变 |
| 订单状态 | 无 `cancel_pending`、`closing` | 有 |
| `orders.grade` | 必填 | 没有到达交易所的订单为 `null` |
| `orders.unfilled_reason_source`、`funnel.reason_source` | 无，转换后为 `null` | 有 |
| `alerts.order_id` | 无，转换后为 `null` | 有 |
| 告警种类 | 13 种 | 另加 `ledger_incident` 与订单管理的种类；未登记的写 `oms_other`，说明中带原名 |
| `converted_from` | 无 | 由旧版转来时写最初的版号，否则为 `null` |

`/3` 比 `/2` 多两处：订单状态 `disputed`，以及 `orders.closure`（旧版转换后为 `null`）。漏斗与订单一样，有 `reason_source` 必有 `reason`。

`/4` 比 `/3` 多：

- `source`：转换所据的原件，写实际读到的 `schema_version` 与内容摘要 `sha256`（按 [data-contracts.md](data-contracts.md) 的规范 JSON 计算，不是文件字节）。原生文件与 `converted_from` 同为 `null`，只有一个为空即拒绝。`converted_from` 早于 `source.schema_version` 的，是那份文件自称的来源，页面写“未核对”。
- `account.market_environment`：行情环境，可以与账户环境 `environment` 不同，例如合成行情配 `replay` 账户。行情是合成的，账户页一律显示合成数据横幅；为 `null` 而账户不是 `synthetic` 的，显示“行情环境未注明”，旧版转换后即如此。`synthetic`、`demo`、`prod` 账户只能配同名行情。
- 漏斗的 `reason_source` 可写 `replay_trace`，用于 `not_arrived` 与 `still_open`，由回放记录推出。
- 原生文件中，订单的 `unfilled_reason` 与漏斗 `partially_filled`、`unfilled` 的 `reason` 必须注明来源。因此抹去转换标记不能使来源未注明的原因显得已核对。这不是防伪：文件里本来就没有待说明的原因时，抹去全部标记后与原生文件无从区分。

转换只在读取时进行，生成页面只收原件，不收转换后的副本：副本里的摘要可以自行填写，没有原件就无从核对。摘要说明读到的是哪一份，不证明那份文件本身可信。

## 共同字段

`schema_version`、`converted_from`、`section`、`environment`（`synthetic`、`replay`、`paper`、`demo`、`prod`）、`run_id`、`evidence`、`alerts`。

- `evidence`：`evidence_id`、`kind`、`ref`（段内位置、表键或文件名）、`sha256`。其他记录的 `evidence_id` 都必须在这里找到。
- `alerts`：`kind`、`order_id`、`severity`、`markets`、`start_ns`、`end_ns`（未恢复为 `null`）、`effect`（降级结果）、`recovery_evidence_id`、`evidence_id`。积压、时钟漂移、规则变更由产生它的模块写入；断档、资金差异、未知订单等可由输入推出的，看板自行生成；订单管理的告警种类与 [oms.md](oms.md) 第 6 节同名。订单管理已按 `order_id` 告警的未知订单不重复列出。

数值沿用 [data-contracts.md](data-contracts.md) 第 1 节：价格 `_e4`，数量 `_e2`，金额 `_e6`。概率与分数用十进制文本。价格一律在 YES 轴，买 NO 也写 YES 轴价格，不再取补。

## `account`

- `entries` 与 [`ledger_entry.schema.json`](../contracts/ledger_entry.schema.json) 相同。成交分录的 `cause_id` 等于 `fill_id`，结算分录的等于 `settlement_id`（账本写作 `<ticker>#<revision>`）。更正先写带 `reverses` 的冲销，再按原类型补记；归因只看未被冲销的分录，顺序取分录顺序。
- `orders.side` 是买入的一侧；平仓就是买入另一侧。`decision_quote` 是策略决策时可见的最优买卖价，`arrival_quote` 是订单到达时交易所线上的最优买卖价，任一侧缺报价即写 `null`。
- `orders.state` 为 `pending`、`open`、`partially_filled`、`cancel_pending`（撤单未确认）、`closing`（已终结、成交未到齐）、`disputed`（终态未对齐，待人工更正）、`unknown`、`filled`、`canceled`、`rejected`。前七种未了结，不算未成交机会，页面单列。
- `orders.closure` 是账本当前采用的终态：`reason`、`filled_e2`、`evidence_id`，以及对方给过的全部说法 `claims`（`filled_e2`、`reason`、`evidence_id`）。取自订单管理的 `ledger_reason`、`ledger_closed_e2`、`ledger_evidence_id`、`claims`，含人工更正；没有接订单管理或账本尚未记终态时为 `null`。拒单、过期、撤单的计数以它为准，不从成交量推断。`disputed` 必须带 `claims`，页面把两边都列出，不计入已了结。已了结的订单须与它相容，否则拒绝：`filled` 对 `filled` 且全部成交；`canceled` 对 `cancelled`、`expired`、`ioc_remainder` 或 `fok_unfilled`，未全部成交且 `unfilled_reason` 相同；`rejected` 对 `rejected` 且零成交，原因不同时来源只能是 `order_management`；入账成交之和都须等于 `filled_e2`。未了结而带 `closure` 的只能是 `cancel_pending`、`closing`、`disputed`：账本声明量与各份说法都不超过委托量，账本声明量不小于已入账量，`closing` 须大于已入账量。来源为 `venue_report` 的原因须与终态相符，没有 `closure` 时也一样。
- `orders.qty_e2` 是批准量，缩量后的即缩量后的数；未获批准的才写原委托量。没有 `closure` 时仍核对成交：`rejected` 与 `fok_unfilled` 必须零成交，来源为 `venue_report` 的撤销、过期、余量作废须少于批准量。由旧版转来而没有注明来源的只标未核实，不拒绝。
- `orders.grade` 是撮合给出的证据等级，没有到达交易所的订单写 `null`，`unfilled_model_e2` 是未成交量中被折扣、参与率或此前消耗挡住的部分，`maker_unmodeled` 表示挂单期间可能已成交而未计，此时损益不可认证。
- `fills` 的费用分三项：`trade_fee_e6`、`rounding_e6`（舍入）、`rebate_e6`（返还），净费用为前两项减返还，与账本 `FillPosting` 相同。对账逐笔比较；`level_yes_price_e4` 是所吃的公开价位，只有恶化情景下才与成交价不同。
- `certification_issues` 原样取自账本的 `certification_issues()`，不为空时页面写明不作收益结论。
- `scenario` 是本次运行的情景，名称与实验登记、撮合相同：`base`、`latency_x2`、`visible_size_half`、`worse_one_tick`、`joint`。`scenario_results` 汇总各情景、各等级的净损益。B 级只给五个标准情景的区间，缺一个就不给。
- `settlements` 的更正写成新记录，用 `supersedes` 指向被取代的一条，公布时刻可与原来相同，不得更早。
- `positions` 与 `equity` 的估值给上下界，用可执行深度，不用中价。
- `lot_method` 目前只有 `fifo`，用于把平仓成交对应到开仓成交。

## `model`

- 每行带 `coverage`（打分数除以应答数）、`skipped`（未打分原因与数量）、`exploratory`、`effective`（有效样本数）。只看打分样本会掩盖放弃。
- `attempts` 是同族累计尝试次数，`corrected_for` 是区间实际校正的次数，`alpha` 是显著性水平；上下界各为单侧水平 `alpha ÷ corrected_for`。
- `comparison` 是模型减基准的成对比较。
- `split` 为 `blind` 时只写 `verdict`，带任何分数、分层或分箱都会被拒绝。

## 从正式输出转换

[`src/kqr/report/adapt.py`](../src/kqr/report/adapt.py) 只读取传入的对象，不导入账本、订单管理等模块，也不写入。

| 函数 | 输入 |
|---|---|
| `account_section` | 账本 `Book`、撮合 `records()`、回放 `trace`；可选报价、各情景结果、订单管理 `Oms` |
| `replay_section` | `ReplayResult`、撮合记录、`sim.evidence.Interval`；可选两种同刻规则的比较与第二次运行 |
| `evaluation`、`blind`、`model_section` | `ForecastReport` 与 `Comparison`；盲测只收 `Verdict` |

- 结算只取账本 `outcomes()` 中已接受的，不接收调用者另传的结果。被隔离的事实列为 `ledger_incident` 告警，没有结果的到账、属于另一版的到账都不写成已到账。
- 成交以账本 `accepted_fills()` 为准，回放中同编号的回报须逐字段相同，入账明细的归属与数量也须相符。
- 委托的环境须与账本相同；账本预留、撮合记录、回放记录与订单管理中的同一委托须逐项相同，否则拒绝。
- 撮合记录与回放记录双向核对：到达、逐笔成交与终态须一一对应，缺少、多出或不同都拒绝；没有到达记录的委托才计为“未到达”，撤单请求按 `request_id` 区分。账户自行撤单记在回放的 `guard` 里，与风控放行的请求一样核对；它不算意图，也不表示停机，页面不据此告警。行情环境（实体首项）与账户环境（请求内容）可以不同，分别核对：前者对运行清单，后者对账本，后续请求、到达与回报对原委托；账户页没有清单，传入 `market_environment` 才能核对前者，不传只核对全程一致。请求编号绑定实体与完整内容：内容相同的是重发，只计一次；内容不同即拒绝。每次送出至多到达一次，多出的到达即使逐字段相同也拒绝；重发的委托可以在不同时刻到达，只有首次到达被受理，受理、挂单、拒单与成交都须在那一刻，其余到达只能得到“重复”，每次至多一份。撤单的目标须是此前已送出的委托，可以先于它到达。拒撤回报须与撤单的编号、目标、到达时刻和当时委托是否已到达一致，每次到达至多一份；没有回报的撤单可能仍在途，不拒绝，也不据此判断结果。撤成的终态用原委托编号，只在撮合记录写明由撤单终结时，核对那一刻有目标相同的撤单到达。账户页与回放页用同一套核对，回放页另核对清单与记录的摘要。成交时刻、盘口证据与终态时刻两侧都有，也须相同。证据等级与公开价位只存在于撮合记录，无从用回报核对。
- `unfilled_reason_source` 与漏斗的 `reason_source` 注明未成交原因的来源：`venue_report` 是回报里的终态原因，已核对；`venue_record` 只见于撮合记录，未核对；`order_management` 来自订单管理。来源不同的同名原因分开计数；由旧版转来而没有来源的写“来源未注明”，不算已核对。
- 接了订单管理且账本已记终态时，`unfilled_reason` 用账本采用的原因，与回报相同才标 `venue_report`。从未发出或认定未下成的订单，账本终态是 `rejected`，`unfilled_reason` 另写本方原因，页面分开计数。
- 只能给出末态：估值时刻早于账本、回放记录或告警的最后一项即拒绝，不能当作较早时刻的快照。
- 同一证据编号的种类、位置或摘要不同，同一成交有两份内容，同一份盘口有两种报价，均拒绝，不留其中一份。
- 成交回报可能乱序送达，按交易所序号与撮合的逐档成交对应；账本里有记录中没有的成交，即报错。
- 没有订单管理时，订单状态以账本已确认的为准：交易所已终结但终态没有入账的写 `unknown`，成交未到齐的写 `closing`。
- 单个市场的估值取账本 `equity()` 在有无该市场报价时之差，不另算费用。
- 盘口无效的区间写 `gap`，计入失效，即使其他输入仍够 A 级。没有传入的检查写“未运行”。同刻次序两种规则结论不同时该项不通过，只能报告区间。
- Brier 的界限截到 0 与 1 之间。

## 归因

净损益只取自分录：`realized_pnl` 与 `adjustment` 的贷方净额减 `fees` 的借方净额。归因从订单、成交、结算独立计算，用来解释净损益。

设 `d = +1`（买 YES）或 `−1`（买 NO），`M` 为决策时中价，`T0`、`T1` 为决策时与到达时的对侧最优价，`L` 为公开价位，`p` 为成交价，均在 YES 轴。

| 项 | 每张 | 计入净损益 |
|---|---|---|
| 到期支付差额 | `d(S − M开)`，`S` 为结算值 | 是 |
| 提前退出 | `d(M平 − M开)` | 是 |
| 点差 | `−d(T0 − M)`，开平仓各一次 | 是 |
| 延迟 | `−d(T1 − T0)` | 是 |
| 深度滑点 | `−d(L − T1)` | 是 |
| 压力假设 | `−d(p − L)`，不是真实滑点 | 是 |
| 费用 | 每笔成交的净费用，加账本在标量结算时记入 `fees` 的舍入 | 是 |
| 调整 | 账本 `adjustment` 科目 | 是 |
| 无基准 | 开仓或平仓缺任一报价时，该批全部价差 | 是 |
| 残差 | 账本净损益减以上各项 | 单列，非零即告警 |
| 未成交机会 | `d(S − T0) × 未成交量`，未扣费用 | 否，备查 |
| 资金占用 | 预留与持仓成本对时间的积分 | 否，备查 |

到期与退出从**决策时中价**起算，所以点差、延迟、滑点与压力假设各出现一次，合起来正好是从中价到成交价的距离。若从成交价起算再减去这几项，就会重复扣。

未平仓部分不进入归因，另列成本与可清算价值的上下界。

## 运行

```bash
PYTHONPATH=src python -m kqr.report --demo --out /tmp/report            # 全部合成
PYTHONPATH=src python -m kqr.report --quality build.json --quality-environment prod --out <仓库之外的目录>
```

输出是静态 HTML，不启动服务，不含脚本、表单与外部资源。非合成数据拒绝写进任何 Git 工作区。
