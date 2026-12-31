# kalshi-quant-research

Kalshi 预测市场的量化研究基础设施：只读采集、点时可见数据、回放、统一账本与研究登记。

目标是从任意一笔模拟交易反查决策时可见的信息、价格与数量、模型版本、成交假设、费用和资金变化。先证明结果可信，再判断是否值得投入资金。研究结论可以是放弃策略。

当前处于 **G0 设计阶段，尚未通过审核**，没有业务代码，也没有交易能力。进度见 [STATUS.md](STATUS.md)。

## 阅读顺序

| 想了解 | 文件 |
|---|---|
| 边界、进程、部署、执行隔离 | [docs/architecture.md](docs/architecture.md) |
| Kalshi 协议版本、能力矩阵、易错语义 | [docs/kalshi-protocol.md](docs/kalshi-protocol.md) |
| 字段、单位、时间、去重、质量 | [docs/data-contracts.md](docs/data-contracts.md)，[contracts/](contracts/) |
| 撮合、费用、账本 | [docs/replay-and-ledger.md](docs/replay-and-ledger.md) |
| 研究规则与晋级标准 | [docs/research-protocol.md](docs/research-protocol.md) |
| 下一阶段如何验收 | [docs/g1-acceptance.md](docs/g1-acceptance.md) |
| 规则映射 | [BTC 15 分钟](research/rule-mapping-btc15m.md)，[天气日最高温](research/rule-mapping-weather-high.md) |
| 外部数据与开源项目 | [research/data-sources.md](research/data-sources.md)，[research/external-repos.md](research/external-repos.md) |
| 计划、决策、风险 | [PLAN.md](PLAN.md)，[DECISIONS.md](DECISIONS.md)，[RISKS.md](RISKS.md) |

## 自检

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python tools/check_g0.py
```

离线运行，只用合成数据。

## 使用边界

仓库公开，只接受代码、工程规范与合成夹具，不接受真实行情样本、凭据或账户信息。规则见 [AGENTS.md](AGENTS.md)。本仓库未授予开源许可，非投资建议。
