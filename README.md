# kalshi-quant-research

Kalshi 预测市场的量化研究基础设施：只读采集、点时可见数据、回放、统一账本与研究登记。

目标是从任意一笔模拟交易反查决策时可见的信息、价格与数量、模型版本、成交假设、费用和资金变化。先证明结果可信，再判断是否值得投入资金。研究结论可以是放弃策略。

G0 设计已通过 PM 审核，其余阶段均未验收。没有真实下单能力。进度见 [STATUS.md](STATUS.md)。

## 阅读顺序

| 想了解 | 文件 |
|---|---|
| 边界、进程、部署、执行隔离 | [docs/architecture.md](docs/architecture.md) |
| Kalshi 协议版本、能力矩阵、易错语义 | [docs/kalshi-protocol.md](docs/kalshi-protocol.md) |
| 字段、单位、时间、去重、质量 | [docs/data-contracts.md](docs/data-contracts.md)，[contracts/](contracts/) |
| 撮合、费用、账本 | [docs/replay-and-ledger.md](docs/replay-and-ledger.md) |
| 研究规则与晋级标准 | [docs/research-protocol.md](docs/research-protocol.md) |
| 下一阶段如何验收 | [docs/g1-acceptance.md](docs/g1-acceptance.md) |
| 规则映射 | [BTC 15 分钟](research/rule-mapping-btc15m.md)，[天气日最高温](research/rule-mapping-weather-high.md)，[逐项证据](research/rule-mapping-evidence.md) |
| 外部数据与开源项目 | [research/data-sources.md](research/data-sources.md)，[research/external-repos.md](research/external-repos.md) |
| 提审须附的内容与开源对照 | [docs/review-report.md](docs/review-report.md) |
| 计划、决策、风险 | [PLAN.md](PLAN.md)，[DECISIONS.md](DECISIONS.md)，[RISKS.md](RISKS.md) |

## 自检

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python tools/check_g0.py
.venv/bin/python -m pytest
```

离线运行，只用合成数据和本机模拟服务器。

## 采集公开目录

不需要密钥，只发 `GET`。数据写到仓库以外的目录：

```bash
PYTHONPATH=src .venv/bin/python -m kqr.ingest --environment prod --series <系列代码> --data-dir <目录>
```

同一目录只允许一个写进程、一个环境。中断后重跑即从检查点续传。

## 离线重建

由原始段重建质量报告，不联网，不改动采集目录。输出须是采集目录之外的新文件：

```bash
PYTHONPATH=src .venv/bin/python -m kqr.build --data-dir <目录> --plan <计划> --out <报告>
```

计划由一次独立的公开目录采集生成，须在报告时段结束之后采集，并放在单独的目录：

```bash
PYTHONPATH=src .venv/bin/python -m kqr.ingest --environment prod --series <系列代码> --data-dir <目录采集目录>
PYTHONPATH=src .venv/bin/python -m kqr.plan --catalog-dir <目录采集目录> --series <系列代码> --start <时间> --end <时间> --out <计划>
```

## 定时采集天气

公开数据，不需要密钥。配置示例见 [examples/weather.json](examples/weather.json)：

```bash
PYTHONPATH=src .venv/bin/python -m kqr.external --environment prod --config examples/weather.json --data-dir <目录>
```

常驻运行，重启后自动续上；加 `--once` 只执行一次。目录须与盘口录制分开。

## 重建天气样本

由原始预报批次到分桶概率，可逐条追溯。合成数据可直接运行，步骤见 [docs/weather-study.md](docs/weather-study.md)。

## 录制行情

需要只读密钥与常驻机器，步骤见 [docs/recording-machine.md](docs/recording-machine.md)。

## 使用边界

仓库公开，只接受代码、工程规范与合成夹具，不接受真实行情样本、凭据或账户信息。规则见 [AGENTS.md](AGENTS.md)。本仓库未授予开源许可，非投资建议。
