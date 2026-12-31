# 七个规则映射的逐项证据

供核定 `src/kqr/catalog/mappings.py`（#34）中七个 `proposed` 指纹。取证日 2026-12-31，由开发报告。规则与条款原文不入库，下文为转述；统计只列汇总数。

## 原始证据

| 证据 | 来源 | SHA-256 |
|---|---|---|
| BTC 条款 | [CRYPTO.pdf](https://assets.kalshi.com/contract_terms/CRYPTO.pdf) | `fde90b9c0825df277b0b2b2be6239af221eafd01a624c1b2d3a9eaff2d6fe75c` |
| 气温条款 | [GLOBALTEMPERATURE.pdf](https://assets.kalshi.com/contract_terms/GLOBALTEMPERATURE.pdf) | `7d0bc031326bf6adcf0e5b50757a9f56c4e30bf21d84e331906869d39411c5a7` |
| 逐市场规则文本 | 公开接口 `/markets/{ticker}` 与 `/series/{series}`，天气用 `tools/check_weather_rules.py` 复核 | 指纹即归一化文本的摘要 |
| 历史结算 | 公开接口 `/historical/markets`，三个系列各取 1,000 个 | 未入库 |

## KXBTC15M（指纹 `bac3b0ed…`）

| 项 | 结论 | 依据 | 状态 |
|---|---|---|---|
| 指数 | CF Benchmarks 的 BRTI | 规则文本；条款写结算源为 CF Benchmarks，具体指数由交易所在规则中指定 | 已核 |
| 判定 | 收盘前 60 秒均值不低于开盘前 60 秒均值 | 规则文本 | 已核 |
| 相等 | YES | 规则用 at least，条款把它定义为大于或等于 | 文本已核。1,000 个样本中没有相等的，**无实例** |
| 目标价 | 开盘前一窗的均值 | 相邻合约 998 对，目标价与前一合约最终值全部相同 | 已核 |
| 结果 | 与最终值、目标价一致 | 1,000 个样本无一矛盾 | 已核 |
| 缺数据 | 受影响的行权判 NO | 条款 | 已核 |
| 事后修订 | 到期后的指数修订不计 | 条款 | 已核 |
| 窗口端点 | 规则写“之前 60 秒”，频道文档写左开右闭 | 两处文档说法不同，差一个采样点 | **待验**，须用 BRTI 逐秒值复算 |
| 舍入 | 取两位小数，规则没写舍入方式 | 规则文本 | **待验**，同上 |

## KXHIGHNY 与 KXHIGHCHI（各三个指纹）

两个系列用同一份条款，规则文本只有地点不同，分别为纽约 `CLINYC` 与芝加哥 `CLIMDW`。

| 项 | 结论 | 依据 | 状态 |
|---|---|---|---|
| 结算源 | The Weather Company 优先，其次 NWS，再次当地气象机构 | 条款；规则文本指名前者 | 已核 |
| 地点 | `CLINYC`、`CLIMDW` | 规则文本 | 已核 |
| 站点 | KNYC、KMDW | 条款只说未指明时用当地官方主站；规则没有写站号。最终值与这两站的 NWS 日报每天相同，见“天气样本核对” | **推断，有数值证据** |
| 日界 | 当地标准时间一日 | NWS 日报的口径。条款与规则都没有写 TWC 的日界。纽约有一天可排除民用日，芝加哥没有可区分的样本 | **推断，直接证据少** |
| 上下界 | 见下表 | 条款：between 两端都含，above 与 below 为严格 | 已核 |
| 单位与精度 | 华氏度，按来源的完整精度，不作媒体式取整 | 规则文本、条款。样本最终值全为整数 | 已核，**小数值没有保证** |
| 修订 | 只用首个非初步报告，样本与此一致，见“天气样本核对”；交易所认定重大错误时可等修订，到期后的修订不计 | 条款 | 已核 |
| 缺数据 | 按交易所认定的最后公允价结算 | 条款 | 已核，属异常支付 |

现行结算源（The Weather Company）下，最终值恰好落在边界上的历史合约：

| 指纹对应的比较 | 恰在边界 | 纽约 | 芝加哥 | 结果 |
|---|---|---|---|---|
| between | 等于下界 | 46 | 63 | 全部 YES |
| between | 等于上界 | 32 | 32 | 全部 YES |
| less | 等于上界 | 18 | 10 | 全部 NO |
| greater | 等于下界 | 1 | 2 | 全部 NO |

## 天气样本核对

由 `tools/check_weather_rules.py` 逐指纹计算，不含温度与价格。范围固定为市场日 2026-09-03 至 2026-12-30，两系列各 119 天、714 份，全部属于现行六个指纹。更早的合约文本不同，不计入。

两系列的结论都是 `complete`：每天的合约都已结算，行权区间首尾相接、恰好覆盖全部温度，没有缺桶；两个接口都已沿 `cursor` 取到末页；每天有正式日报；夏令时的 59 天每天观测足够；重复收到的合约内容一致。它只说明样本完整且没有反例，不等于批准映射。

| 系列 | 指纹 | 份数 | 其中 YES | 下界：低 1 度内 / 相等 / 高 1 度内 | 上界：低 1 度内 / 相等 / 高 1 度内 | 相等的样本（省略系列前缀） |
|---|---|---|---|---|---|---|
| KXHIGHNY | between `80a6c819…` | 476 | 96 | 60 / 47 / 49 | 47 / 49 / 30 | `26DEC01-B48.5`、`26DEC08-B49.5` |
| KXHIGHNY | greater `6cd97d2b…` | 119 | 0 | 3 / 1 / 0 | — | `26NOV21-T65` |
| KXHIGHNY | less `26f27a9d…` | 119 | 23 | — | 12 / 17 / 25 | `26DEC16-T57` |
| KXHIGHCHI | between `c7692ef5…` | 476 | 109 | 43 / 65 / 44 | 65 / 44 / 57 | `26DEC02-B55.5`、`26DEC01-B46.5` |
| KXHIGHCHI | greater `010f0ccd…` | 119 | 2 | 6 / 2 / 2 | — | `26NOV28-T55` |
| KXHIGHCHI | less `5c5e9698…` | 119 | 8 | — | 1 / 10 / 7 | `26DEC06-T52` |

结果与规则推算全部一致。**纽约 greater 没有出过 YES**，这一侧只有文本依据。

| 核对 | 纽约 | 芝加哥 |
|---|---|---|
| 最终值等于该站首个正式日报 | 119 / 119 天 | 119 / 119 天 |
| 其中当天初步日报的数值与正式日报不同 | 14 天 | 7 天 |
| 正式日报改过数值 | 0 天 | 0 天 |
| 夏令时期间可比的天数 | 59 | 59 |
| 观测排除民用日 | 1 天（2026-10-17） | 0 天 |
| 观测排除标准时一日 | 0 天 | 0 天 |
| 两种日界下观测都高于最终值 | 0 天 | 0 天 |

- **站点**：每天相等，支持以这两站的日报作数值代理。它不证明 The Weather Company 直接读取该站。
- **修订**：初步与正式不同的日子里，最终值都取正式值。样本中没有正式日报改值的情形，“首个”与“最后一个”无从区分。
- **日界**：NWS 日报以当地标准时统计，最终值又与它每天相同，这是间接证据。直接证据只有一天：该日民用时 0 点至 1 点的观测高于最终值。逐小时观测只是最高温的下限，所以只用“观测高于最终值半度以上”来排除，不用“相等”来证明。

### 复跑

以下均为公开数据，自行下载。原始文件与摘要只留在本地审计目录，不入库。

1. 合约，依次取：`/historical/cutoff`、`/series/{系列}`、`/markets?series_ticker={系列}&limit=1000`、`/historical/markets?series_ticker={系列}&limit=1000`。后两者都沿 `cursor` 翻到空 `cursor` 为止，不加其他筛选条件。[历史接口](https://docs.kalshi.com/getting_started/historical_data)收分界时刻之前结算的合约，现行接口收其余；历史接口后取，免得合约在两次请求之间移走而两边都没有。
2. 日报原文：IEM `https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?pil=CLINYC&sdate=2026-06-11T00:00Z&edate=2027-01-01T00:00Z&limit=9999&fmt=text&order=asc`，芝加哥用 `CLIMDW`。
3. 观测：IEM `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=NYC&data=metar&year1=2026&month1=6&day1=10&year2=2026&month2=11&day2=3&tz=Etc/UTC&format=onlycomma&missing=M&report_type=3&report_type=4`，芝加哥用 `MDW`。

下载后立即写清单，把输入冻结下来。摘要不符时工具拒绝运行；复核同一结论须用同一份清单与文件，重新下载的是另一份快照。

```json
{"cutoff": {"path": "cutoff.json", "…": "…"},
 "series": {"path": "series.json", "url": "…", "fetched_at": "2026-12-31T00:00:00Z", "sha256": "…"},
 "markets": [{"path": "historical.json", "…": "…"}, {"path": "live.json", "…": "…"}],
 "reports": {"path": "CLINYC.txt", "…": "…"}, "observations": {"path": "NYC.csv", "…": "…"}}
```

```
python tools/check_weather_rules.py --manifest KXHIGHNY.json --series KXHIGHNY --timezone America/New_York --from 2026-09-03 --to 2026-12-30
```

芝加哥用 `America/Chicago`。退出码 0 为 `complete`；3 为以下三种，只可作诊断：`contradicted` 有反例；`incomplete` 样本不全、有重复矛盾，或分页不能证明已取全；`unexplained` 有观测在两种日界下都高于最终值。

观测直接读 METAR 报文：有精确温度组（`T` 组，十分之一摄氏度）的用它，没有的只知道整数摄氏度，两者都取该精度所容许的最低值。下载方换算好的华氏列把整数摄氏度当精确值，会虚高近一度，不用。

日报按报头的 UTC 签发时刻排序，更正版会沿用正文里的旧时刻，所以不用正文时刻。“正式”指写 YESTERDAY 且在气候日之后签发，“初步”指写 TODAY 且当天签发，其余组合算作认不出。同一时刻有两份不同的首个正式日报时，不任选。

## 请核定的范围

`mapped` 只表示“合约含义已核定，定义可供查询”。它不证明能复算结算：上面标为待验或推断的字段，在映射里继续保持 `unverified`、`assumed_local_standard`、`inferred`。据此请逐系列判断：

1. **KXHIGHNY、KXHIGHCHI**：合约含义由条款、规则文本与边界实例三方印证。未决的站点与日界只影响用 NWS 数据作代理的模型，标签始终取交易所最终值。开发建议批准。
2. **KXBTC15M**：合约含义已核，端点与舍入要等 BRTI 权限才能复算。开发建议批准定义查询，同时保留“不得认证 BTC 概率模型或声明结算复算通过”的限制。

条款摘要与上表不同，或规则文本变化，都须重新核定。
