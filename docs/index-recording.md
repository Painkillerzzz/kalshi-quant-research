# 结算指数录制

录制交易所转发的 CF Benchmarks `BRTI`，用于复算 KXBTC15M 的结算、估计波动率。机器、密钥与常驻方式同 [recording-machine.md](recording-machine.md)；本录制是**另一个进程、另一个数据目录**，不影响盘口录制。

## 依据与许可

| 事项 | 官方说明 | 状态 |
|---|---|---|
| 频道 | [`cfbenchmarks_value`](https://docs.kalshi.com/websockets/cfbenchmarks-value.md)，约每秒一条，附滚动 60 秒均值；整刻钟前一分钟另附 `(收盘−60 秒, 收盘]` 的均值 | 文档 |
| 权限 | 频道只写明须认证；可用指数以 `indexlist` 为准，订阅得到确认不代表该指数可用 | 本账户**待验** |
| 历史 | [REST 转发](https://docs.kalshi.com/cfbenchmarks/rest-passthrough.md)，账户须另行开通；每次请求 50 个读取令牌 | 本账户**待验** |
| 费用 | 两份文档均未提到单独收费 | 文档 |
| 留存 | [Developer Agreement](https://assets.kalshi.com/Kalshi-Developer-Agreement.pdf) 3.1：只可为便利自己在 Kalshi 的交易而存储，不得以任何方式分享给第三方 | 文档 |
| 指数方条款 | [CF Benchmarks](https://www.cfbenchmarks.com/legal/terms-of-service)：使用与分发其数据须取得许可，未经书面许可不得存储或传播 | 经交易所取得的数据是否另需许可**未见说明**，由负责人判断 |

因此数据只在录制机器内部留存，不进仓库、不进 PR、不转交。若频道被拒或需要付费，停在这里，不以其他现货指数代替。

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
| `历史接口，…：可用，N 个点` / `不可用（状态码）` | 历史是否开通，不影响录制。可用时，录制之前的样本可以另行回补 |

## 录制

```bash
PYTHONPATH=src .venv/bin/python -m kqr.external.cfbench --environment prod --key-dir <密钥目录> --data-dir <独立目录>
```

- 默认两路冗余连接，各自完整落盘，去重在离线时进行。每 15 分钟封段一次，封段后才能读取。
- 每条原文一字不改，另记本机收到时刻、连接与逻辑订阅标识。缺秒不补值、不插值。
- 15 秒没有读得出且源时间更新的推送即重连；坏帧与重发的旧值照样留存，但不算恢复正常。断线一直重试。权限被拒时立即提示，每 5 分钟重试一次；恢复后提示一次。
- 以 `SIGTERM` 停止会正常封段。写盘失败（含空间用尽）时以非零退出，由进程管理器隔 60 秒重启；已落盘的数据不受影响，其间是缺口。本程序不另设低空间提醒，由同一磁盘上的盘口录制负责。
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
| `source_to_exchange_ms`、`source_to_local_ms` | 源时间到交易所、到本机的延迟；后者含本机时钟误差 |
| `replayed_after_open` | 重连后是否补发建连之前的值 |
| `unreadable`、`unreadable_averages` | 读不出的推送与均值各有多少 |
| `conflicts`、`extra_fields` | 同一时刻是否出现不同的值，按数值比较，小数位数不同不算；上游是否附带更正或重复标记 |
| `quarter_average` | 用逐秒值复算交易所给出的整刻钟均值，收盘秒含或不含各有几个相符 |

`quarter_average` 只核对频道文档的窗口定义，**不等于**合约结算的口径；后者须另取已结算合约的 `floor_strike`、`expiration_value`、`result` 逐份复算。这些字段在公开目录里事后可取，用 `python -m kqr.ingest` 采到另一个目录，不必与指数同时录。

需要核对每秒 5 次的频道时，加 `--channel cfbenchmarks_value_5hz` 与另一个目录录一小段，再用 `--against <该目录>` 比较同一时刻的值。
