# 结算指数录制

录制交易所转发的 CF Benchmarks `BRTI`，用于复算 KXBTC15M 的结算、估计波动率。机器、密钥与常驻方式同 [recording-machine.md](recording-machine.md)；本录制是**另一个进程、另一个数据目录**，不影响盘口录制。

## 依据与许可

| 事项 | 官方说明 | 状态 |
|---|---|---|
| 频道 | [`cfbenchmarks_value`](https://docs.kalshi.com/websockets/cfbenchmarks-value.md)，约每秒一条，附滚动 60 秒均值；整刻钟前一分钟另附 `(收盘−60 秒, 收盘]` 的均值 | 文档 |
| 权限 | 频道只写明须认证；可用指数以 `indexlist` 为准，订阅得到确认不代表该指数可用 | **实测**可用（2026-12-31 自检，只读密钥） |
| 历史 | [REST 转发](https://docs.kalshi.com/cfbenchmarks/rest-passthrough.md)，账户须另行开通；每次请求 50 个读取令牌。[上游说明](https://docs.cfbenchmarks.com/api/rest/historical-values)：`timestamp` 是时段起点，须取整到时段；数据至多在时段结束一小时后齐全 | **实测**可用，覆盖范围待探测 |
| 费用 | 两份文档均未提到单独收费 | 文档 |
| 留存 | [Developer Agreement](https://assets.kalshi.com/Kalshi-Developer-Agreement.pdf) 3.1：只可为便利自己在 Kalshi 的交易而存储，不得以任何方式分享给第三方 | 文档 |
| 指数方条款 | [CF Benchmarks 条款](https://www.cfbenchmarks.com/legal/terms-of-service)：使用与分发须取得许可，未经书面许可不得存储或传播 | 文档 |
| 转发数据的使用声明 | CF Benchmarks 与 Kalshi 的 [2024 年许可协议](https://cftc.gov/filings/ptc/ptc12112410972.pdf)附表 6 要求 Kalshi 向用户声明：访问数据只为便利自己交易相关合约；未经书面许可，不得以任何形式（含电子与录制）复制 | 文档；该声明现行版本及它与上述 3.1 如何衔接，**未核清** |

**在取得书面许可或负责人据此单独授权之前，不启动录制、探测或回补。** 获准之后，数据也只在录制机器内部留存，不进仓库、不进 PR、不转交。若频道被拒或需要付费，停在这里，不以其他现货指数代替。

## 自检

不写任何数据，输出不含指数数值与密钥，可以转述。

```bash
PYTHONPATH=src .venv/bin/python -m kqr.external.cfbench --environment prod --key-dir <密钥目录> --check
```

| 输出 | 含义 |
|---|---|
| `密钥权限：恰为 read` | 同盘口录制 |
| `频道 …：订阅已确认`、`BRTI 在可用列表中` | 已授权 |
| `BRTI 数据可用：…` | 收到至少 3 条读得出、源时间递增的推送。这一行与上面两行都有才能开始录制 |
| `录制中止：… 已授权，但没有足够的可用数据` | 有权限，但推送缺失、读不出或一直是旧值；附收到与有效的条数 |
| `录制中止：… rejected_9` | 账户没有该频道的权限 |
| `录制中止：… BRTI 不在可用列表中` | 权限之外的可用性问题，核对频道文档 |
| `历史接口，…：可用，N 个点` / `不可用（状态码）` | 历史是否开通，不影响录制。可用时，录制之前的样本可以按下文回补。整小时每秒 5 点时恰为 18000 个 |

## 录制

```bash
PYTHONPATH=src .venv/bin/python -m kqr.external.cfbench --environment prod --key-dir <密钥目录> --data-dir <独立目录>
```

- 默认两路冗余连接，各自完整落盘，去重在离线时进行。每 15 分钟封段一次，封段后才能读取。
- 每条原文一字不改，另记本机收到时刻、连接与逻辑订阅标识。缺秒不补值、不插值。
- 对方约 15 秒没有给出读得出且源时间更新的推送即重连；坏帧与重发的旧值照样留存，但不算恢复正常。15 秒是判定门槛，不是精确时刻：要确认缓冲已读空才断开，因此会晚至多两个等待间隔（各 0.2 秒），接收本身被耽搁时再晚几次耽搁的时间。
- 接收与写盘分在两个线程，做法与提示同盘口录制：磁盘变慢不推迟收到时刻，只推迟落盘；最早一条超过 5 秒未落盘提示 `write_backlogged`，追上后提示 `write_caught_up`。进程或主机此时中断，尚未落盘的部分会丢。
- 接收本身跟不上时，已到的推送还在缓冲里，此时不断开，照常读完。连续积压累计超过 15 秒提示一次 `capture_backlogged`，读空后提示 `capture_caught_up`；常见原因是处理器繁忙。起止时刻也写入段文件。积压没读完连接就断了，提示 `capture_backlog_lost`：未读的推送可能已丢，之后的新连接不会替它报追上。极长的阻塞仍可能使连接的心跳超时而断开，按断线处理。
- 连接保持不等于没有丢帧。是否丢帧看实测报告的 `lanes`、`seq_gaps` 与 `missing_seconds`。对方只推旧值而本机又积压时，要读完积压才能发现，至多再晚一个停滞门槛。
- 断线一直重试。权限被拒时立即提示，每 5 分钟重试一次；恢复后提示一次。
- 以 `SIGTERM` 停止会等全部落盘后退出；连续 30 秒没有任何进展才放弃，以非零退出。写盘失败（含空间用尽）时以非零退出，由进程管理器隔 60 秒重启；已落盘的数据不受影响，其间是缺口。本程序不另设低空间提醒，由同一磁盘上的盘口录制负责。
- 目录里已有其他录制的数据时拒绝启动。

体积为合成消息估算，以实测为准：两路合计每天约 120 MB；用已封段压缩工具处理后约 10 MB。

## 实测报告

```bash
PYTHONPATH=src .venv/bin/python -m kqr.external.cfbench_report --data-dir <独立目录>
```

输出只有计数、时间与延迟，不含指数数值。

| 字段 | 回答的问题 |
|---|---|
| `off_grid`、`decimals` | 源时间戳是否恰在整秒；数值有几位小数 |
| `missing_seconds`、`gaps` | 首末之间缺了哪些秒 |
| `source_to_exchange_ms`、`source_to_local_ms` | 源时间到交易所、到本机的延迟；后者含本机时钟误差，`source_to_local_ms_by_hour` 逐小时列出，用来看何时变慢 |
| `replayed_after_open` | 重连后是否补发建连之前的值 |
| `unreadable`、`unreadable_averages` | 读不出的推送与均值各有多少 |
| `stray_averages` | 5Hz 频道附带的均值个数。该频道不该有，好坏都只在这里计，不进覆盖与核对 |
| `unusable_times` | 源时间不可信的推送：早于交易所收到的时刻一天以上、晚于它 60 秒以上，或该时刻与本机相差一天以上。原帧照留，帧数照计，不进覆盖、均值窗口与延迟 |
| `conflicts`、`extra_fields` | 同一时刻是否出现不同的值，按数值比较，小数位数不同不算；上游是否附带更正或重复标记 |
| `lanes` | 分路列出：连接数与断开原因（`closed`）；该路自身缺的秒；断口数与时长（`break_ms`，前一连接最后一点到后一连接第一点）；读到与留存的帧数（`frames_received`、`frames_kept`，应相等，异常退出或旧版本录制的连接没有帧数，计入 `connections_uncounted`）；最长一次本机阻塞；积压次数，其中未读完的次数（`backlogs_unfinished`，含断线与进程中断）、开始与结束只剩一条记录的次数（`backlogs_unpaired`），以及读完的那些的时长；`clock_set_back` 为其间本机时钟回拨、时长为负的断口与积压数，次数照计，时长不进统计（回拨幅度小于时长时看不出来） |
| `storage` | 接收停顿超过 1 秒的次数与时长；写盘积压超过 5 秒的次数、未追上的次数，以及追上的各次中最久一条等了多久。`write_backlogs_unpaired` 为开始与结束只剩一条记录的次数，是否追上不能确定，另一条多半在损坏段里 |
| `damaged_segments` | 读不了而移走的段数。不为 0 时其余各项都可能偏少，积压也可能跨两次错配，先查明再下结论 |
| `quarter_average` | 交易所给出的整刻钟均值是否就是约定窗口 `(收盘−60 秒, 收盘]` 的均值。每个均值恰好一种结论：`confirmed` 自报窗口与数值都相符；`different` 窗口对而数值不符；`indistinct` 相符，但价格没变，换一种端点也相符；`incomplete` 所需的 60 点缺失或有冲突；`partial` 自报不足 60 点；`conflicting` 各路给出的内容不同；`window_missing`、`window_mismatched` 没有自报起止，或与约定不符。`bounds` 列出自报起止相对收盘的毫秒数。终点写成收盘那一刻或其后 1 毫秒都认；2027-01-01 的实录 49 个整刻钟全部是前一种，数值都含收盘秒。`close_inclusive`、`close_exclusive` 不问自报窗口，只作诊断。`expected` 为首末之间应有的整刻钟数，等于读到的（`quarters`）、`missing` 没有的与 `unreadable` 读不出的之和，各路按同一时点合并；`checkable` 为其中能下结论的，即前三种之和 |
| `trailing_average` | 同样核对每条都附带的前 60 秒均值（`avg_60s_data`），约定窗口为 `[t−60 秒, t)`，每分钟取一次。两种均值的窗口不同，不可互相代替 |

`quarter_average` 只核对频道文档的窗口定义，**不等于**合约结算的口径；后者须另取已结算合约的 `floor_strike`、`expiration_value`、`result` 逐份复算。这些字段在公开目录里事后可取，用 `python -m kqr.ingest` 采到另一个目录，不必与指数同时录。复算用 `tools/reconcile_btc15m.py`，口径与完整性的规则写在它的开头。样本外复验只有一次机会：样本开始之前登记，收齐后先用 `--check-inputs` 加冻结的口径查数据是否齐全，它不做比对；回补范围须比首份开盘早一分钟、比末份收盘晚一小时。

交易所每周四例行维护，日历只说明其间暂停交易，是否挂牌由证据决定：其间若有合约，照常取用并核对；没有合约的，不能只凭日历认定，也不能只凭市场目录没有见到：另用 `python -m kqr.ingest.absence` 取证（公开接口，不需要密钥），按事件代码逐一点查维护时段与两侧对照，并枚举该系列全部事件与市场目录互相核对。取证目录以 `--absence-dir` 交给复算；没有它，或有任何一项对不上，没有合约的维护刻钟一律算缺，样本不完整。取证默认每 2 秒请求一次，只约束本进程，不与同机的其他采集协调；限额可能与它们共用，不要调小，也不要同时另跑公开接口的采集。被限流时按响应要求等待，超过上限或重试用尽即中止，不当作没有挂牌。

**旧版本的收到时刻可能偏晚。** 提交 69e36eb 及更早的版本在接收循环里等待写盘，磁盘慢时收到时刻会晚 1 至 2 秒，源时间与数值不受影响。用作“何时可见”的依据之前，先看 `source_to_local_ms_by_hour`：明显高于平时的时段，收到时刻只能当作上界，不能当作精确的可见时刻。

需要核对每秒 5 次的频道时，加 `--channel cfbenchmarks_value_5hz` 与另一个目录录一小段，再用 `--against <该目录>` 比较同一时刻的值。

## 历史回补

历史接口按小时返回逐点值。先探测，再回补；探测不写数据，两者都不显示数值。

```bash
PYTHONPATH=src .venv/bin/python -m kqr.external.cfbench_history --environment prod --key-dir <密钥目录> --probe
PYTHONPATH=src .venv/bin/python -m kqr.external.cfbench_history --environment prod --key-dir <密钥目录> --data-dir <回补目录> \
  --from 2030-01-01T00:00:00Z --to 2030-01-31T00:00:00Z
PYTHONPATH=src .venv/bin/python -m kqr.external.cfbench_history --report <回补目录> --live <前向录制目录>
```

- **可见性为 V3**：没有当时可读的证据，下载时刻写入 `backfilled_at_ns`。只供事后复算与探索，不得作为认证模型的输入，也不能代替前向录制。
- 历史值可能是修订后的值，而合约条款不采纳到期后的修订。`--live` 把两边同一毫秒的值逐点比对，报告相同、不同与历史中缺少的数量。`offsets_by_hour` 逐小时另把实时值与错开 −2 至 +2 秒的历史值比对：只用前后一秒的值都不同的时刻（`compared`），其余计入 `unchanged`，历史缺点的计入 `incomplete_grid`。恰有一种错开相符的才记入 `unique`，键为历史相对实时的毫秒数；一秒之内几档同价、多种错开都相符的记入 `ambiguous`；都不相符的记入 `matched_nowhere`，可能是历史被修订。这只是线索：`unique` 集中在非 0 处时应去查原因，不能据此改动时间。
- 与前向录制分目录存放，混用时拒绝启动。原文整页留存，另记请求参数、发出与收到时刻、摘要。
- 每小时一段，取得后记检查点；中断或失败后用同一命令重跑，只补缺的。结束不满一小时的时段不取。`--from` 与 `--to` 须恰为 UTC 整小时，范围含起点、不含终点。
- 每次运行先把计划范围与成熟边界落盘。报告给计划内每个小时恰好一种状态：`ok`、`empty`（上游明确给出空列表）、`unusable`（内容不可用）、`failed`（请求失败）、`not_attempted`（中断而未尝试）、`not_mature`（当时可能尚未齐全），合计等于 `planned_hours`；重试成功只计一次。不补值、不抽样，同一毫秒的不同值都保留。
- 探测只把明确的空列表当作没有数据。请求失败、内容读不出或时段不符时立即停止，以非零退出，`earliest_day` 为空并在 `unresolved` 写明日期与原因。结果假定从最早日期起连续可得。
- 默认每秒至多一次请求。30 天为 720 次，原文按 5Hz 估算约 600 MB，压缩前。

`cfbench_history.read(<目录>)` 按时段升序给出每小时的请求窗口、摘要与全部 `(源时间毫秒, 数值原文)`。
