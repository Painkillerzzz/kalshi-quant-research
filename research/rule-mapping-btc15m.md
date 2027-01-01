# 规则映射：KXBTC15M

依据：系列 [合约条款 CRYPTO.pdf](https://assets.kalshi.com/contract_terms/CRYPTO.pdf)、市场对象的 `rules_primary` / `rules_secondary`、[CF Benchmarks 频道说明](https://docs.kalshi.com/websockets/cfbenchmarks-value.md)。下文为转述，示例数值为合成。

| 字段 | 规则含义 | 状态 |
|---|---|---|
| 标的 | CF Benchmarks `BRTI` 的 60 秒简单均值 | 实测，规则文本 |
| 判定 | 收盘前 60 秒均值 **≥** 开盘前 60 秒均值则 YES | 实测，`strike_type=greater_or_equal` |
| 平局 | YES | 条款把 at least 定义为大于或等于；有一份实例，见 [rule-mapping-evidence.md](rule-mapping-evidence.md) |
| 目标价 | 开盘前 60 秒均值，写入 `floor_strike` | 实测：开盘前字段缺失，标题显示待定，开盘后才出现 |
| 相邻关系 | 本合约目标价等于上一合约最终值 | 实测，约三天的连续合约无例外 |
| 精度 | 最终值四舍五入到 2 位小数 | 规则文本没写舍入方式。探索段确定为 `half_up`，新盲测完成前按未验证处理 |
| 采样 | 每秒一值，共 60 个 | 规则文本 |
| 窗口端点 | 频道有两个均值字段：刻钟末分钟的 `last_60s_windowed_average_15min` 为 `(收盘−60s, 收盘]`，普通滚动的 `avg_60s_data` 为 `[t−60s, t)`；规则写“之前 60 秒” | 探索段确定为后者，即 `[收盘−60s, 收盘)`，新盲测完成前按未验证处理 |
| 数据缺失 | 数据不可得或不完整时，受影响的行权判 NO | 条款文本。**这是非对称风险**，买 YES 者承担 |
| 交易时段 | 15 分钟，`open_time` 至 `close_time`，可提前关闭 | 实测 |
| 价格网格 | 两端 0.001，中段 0.01 | 实测，读 `price_ranges`；条款的最小变动为 0.001 |
| 分片 | `exchange_index = 2` | 实测 |
| 费用 | `quadratic`，乘数 1 | 实测；系数见 [replay-and-ledger.md](../docs/replay-and-ledger.md) |
| 结算计时 | 1 秒 | 实测 |

## 时间线（合成）

```text
14:44:00–14:45:00  均值 A 形成（A = 60000.00）
14:45:00           合约开盘，A 尚需经元数据更新才对外可见
14:45:00.8         收到 floor_strike = 60000.00  → available_at
14:59:00–15:00:00  均值 B 逐秒形成
15:00:00           停止交易
之后               B = 60000.00 → 平局 → YES
```

## 建模约束

- 进入最后 60 秒后，已实现的样本固定，只模拟剩余秒数。终值方差随已实现比例收缩，不能继续当成单点终值。
- 目标价可见前不得用于特征。若已实时录制 BRTI，可自行计算 A，但须标明来源是自算。
- 其他交易所现货只能作特征，不能替代结算复算。

## 降级

BRTI 实时与历史都需要认证。新盲测得出通过的结论之前，可以录盘口、逐笔与规则，可以做市场中价基准和标明未验证的探索；**不得**认证 BTC 概率模型或声明结算复算通过。没有 BRTI 的时段不以其他现货替代。
