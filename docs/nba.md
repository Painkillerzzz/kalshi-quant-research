# NBA 单场胜负合约

范围：多个独立上市的单场胜负合约，只做赛前。不含串关、让分、总分、球员盘与滚球。本文随实现更新；全部回归只用合成数据，不声明阶段验收。

## 1. 来源与可得字段

2027-01-01 实测公开接口，不需要密钥。

| 内容 | 接口 | 要点 |
|---|---|---|
| 合约与最优一档 | `/markets?series_ticker=KXNBAGAME` | 每场一个事件、两个市场，主客各一。球队标识在 `custom_strike.basketball_team` |
| 赛程 | `/milestones?related_event_ticker=…` | 有比赛标识、主客队标识、联盟、赛季类型、开赛时刻、状态、更新时刻、两队近五场 |
| 结算源与条款 | `/series/KXNBAGAME` 及其条款文件 | 条款写明含加时 |
| 历史市场 | `/historical/markets`，再接 `/markets` | 两侧按市场去重，共 2054 场，最早 2025-04 |

容易用错的字段：

- `occurrence_datetime` 与 `expected_expiration_time` 是预计结束时刻，比开赛晚约三小时，**不是开赛时刻**。开赛时刻只取里程碑的 `start_date`。
- 事件代码里的日期是美国东部日期，开赛的世界时多在次日。
- `close_time` 结算后会改成实际结束时刻，事后页面不能证明当时的收盘时刻。
- 里程碑的 `status` 由后台任务维护，官方说明会滞后，不能单独用来证明尚未开赛。已见过的取值：`scheduled`、`inprogress`、`closed`、`postponed`。

## 2. 规则制度

规则文本先后有数版，不能混用。

| 时期 | 未能按时开赛时 | 登记 |
|---|---|---|
| 2025 年季后赛 | 两年内补赛则等赛果；取消或平局各付一半 | 无，查询为 `needs_mapping` |
| 2025–26 赛季 | 文本没有写明 | 无，同上 |
| 2026 年 8 月起 | 距原定开赛 48 小时内开赛则等赛果，否则按交易所裁定的公允价结算 | 两个指纹，均为 `proposed` |

公允价由交易所裁量，事先未知。历史上有 3 场延期比赛按此类方式结算，两队各得 0.31 至 0.69 美元，每场合计恰为 1；条款没有承诺合计为 1。

指纹的算法见 [`kqr.nba.rules`](../src/kqr/nba/rules.py)：只去掉球队名与日期，其余文字、结算源与支付方式任一改变都是新指纹，另绑定条款文件摘要。YES 是否等于“本队赢下这一场”由规则文本核对，不由标题推断。**批准权在 PM，批准前真实合约一律不可用。**

## 3. 赛前入样

`NbaCatalog.entry(事件, 决策时刻, 界限)` 给出可入样的比赛，或恰一个拒绝原因。默认界限：距开赛至少 10 分钟，赛程页不超过 30 分钟，目录页不超过 10 分钟。

| 原因 | 含义 |
|---|---|
| `listing_*`、`fixture_*` | 尚未收到、过旧，或赛程状态不是 `scheduled` |
| `fixture_conflict`、`fixture_ambiguous` | 来源同一版两种内容；一个事件对应多场 |
| `not_two_markets`、`teams_unknown`、`teams_mismatch`、`rule_text_mismatch` | 身份或方向对不上 |
| `cannot_prove_pregame` | 余量不足，不能证明尚未开赛 |
| `original_start_unknown` | 第一次看到时已经改过期，48 小时无从起算 |
| `void_expected` | 已改到 48 小时之外，将按公允价结算 |
| `needs_mapping`、`market_not_open`、`split_shards`、`other_league` | 规则未批准；市场未开放；两边资金分片不同；不是 NBA |

赛程的每一版按来源更新时刻排序、从收到时起可知。改期晚到不改写此前的判断，晚到的旧版也不覆盖新版。比赛标识取里程碑标识，比赛日取当时所知开赛时刻的东部日期。

## 4. 留存

改期何时可知、报价何时可见，事后取不回，须前向留存：

```bash
PYTHONPATH=src .venv/bin/python -m kqr.nba.capture --environment prod --data-dir <独立目录>
```

每 60 秒一页目录，每 600 秒一轮赛程，新上市的比赛随到随取。单次约 136 KB 与 186 KB，压缩后估计每天十余 MB。退出码：0 正常，1 中止，`--once` 时有失败项为 2。

这里只有最优一档，能支持组合构建与风险情景，不能推断可成交数量。完整双侧深度由[盘口录制](recording-machine.md)负责，目前没有 NBA 的历史。
