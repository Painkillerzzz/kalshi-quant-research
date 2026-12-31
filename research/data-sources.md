# 外部数据源矩阵

核验日期 2026-12-31。预算为零，未购买任何数据，未使用任何账户。

| 来源 | 用途 | 文档支持 | 账户权限 | 本轮实测 | 历史覆盖 | 费用 | 许可 | 降级 | 待办 |
|---|---|---|---|---|---|---|---|---|---|
| Kalshi REST 公开接口 | 目录、结算、逐笔、K 线 | 是 | 不需要 | 目录、切点、费率变更可读 | 市场自 2021 年 | 免费 | 仅自身交易，不得分享 | — | G1 实测逐笔、K 线、盘口 |
| Kalshi WebSocket | L2 增量 | 是 | 需要只读密钥 | 未测 | 无，仅前向 | 免费 | 同上 | B 级 | 所有者建密钥 |
| BRTI，经 Kalshi | BTC 结算复算 | 是 | 密钥；历史需 entitlement | 未测 | 文档给出历史接口，范围未知 | 经 Kalshi 未见单独收费 | [CF Benchmarks](https://docs.cfbenchmarks.com/api/rest/) 要求许可，禁止再分发 | BTC 模型不认证 | 所有者核实 entitlement |
| TWC / [weather.com/kalshi](https://weather.com/kalshi) | 天气结算源 | 仅网页 | 未见公开接口 | 页面可达 | 未知 | 未知 | 未见授权条款，不抓取 | 用交易所最终值作标签 | 询价前不行动 |
| NWS API | 观测、CLI 报告 | 是 | 不需要 | 站点与 CLI 可读 | CLI 仅保留约一周 | 免费 | [公有领域](https://www.weather.gov/disclaimer) | — | G1 起前向保存每次发布 |
| IEM 存档 | 历史 CLI 日值 | 第三方 | 不需要 | 日值可读 | 覆盖 2026 全年，更早未查 | 免费 | 大学归档，使用条款待核 | 只作核对 | 核对条款与发布时间 |
| NOAA GFS 公开桶 | 单批次预报 | 是 | 不需要 | 当日批次与 `LastModified` 可读 | 保留期未核 | 免费，流量自理 | 美国政府数据 | Open-Meteo | 核对保留期；评估 NBM |
| Open-Meteo Single Runs | 单批次预报，便于取点 | [是](https://open-meteo.com/en/docs/single-runs-api) | 不需要 | GFS、ECMWF 单批次可读 | ECMWF 自 2024-03-14，其他自 2026-04-02 | 免费档每日 1 万次以内 | 数据 CC BY 4.0；免费接口[仅限非商业](https://open-meteo.com/en/terms) | NOAA 原始文件 | 自营交易是否算商业用途未明，确认前不作正式依赖 |
| The Odds API | 体育赔率 | 是 | 付费 | 未测 | — | 付费 | 另核 | 停用 | 需预算 |
| ALFRED | 宏观首发值 | 是 | 免费密钥 | 未测 | — | 免费 | 另核 | 后置 | G5 之后 |

## 结论

1. 天气线可以零预算起步：标签来自交易所，预报来自 NOAA，观测来自 NWS。
2. BTC 线的工程样本可以起步，概率模型取决于 BRTI 权限。
3. L2 与 CLI 发布时间都无法回补，越早开始前向录制，可用于认证的样本越多。
