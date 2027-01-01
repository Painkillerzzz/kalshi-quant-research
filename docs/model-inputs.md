# 表格模型与深度模型接入

研究者从 [共享数据入口](data-access.md) 取决策切片，直接得到特征矩阵或序列张量，训练后把输出写回统一预测记录。全程不需要大模型 SDK、密钥或网络。代码在 [`kqr.learn`](../src/kqr/learn/__init__.py)，是可选部分：核心包与录制不导入它，不装依赖时其余功能照常。

现状：三个数据域都只用合成样本验证过，不声明阶段验收，评分没有研究含义。

## 安装与验收命令

```text
python -m pip install --require-hashes -r requirements-ml.txt
PYTHONPATH=src python -m kqr.learn --domain btc15m --path table --out 新目录
```

`--domain` 可取 `btc15m`、`weather_high`、`nba_game`，`--path` 可取 `table`、`deep`。每次依次完成切分、拟合、保存、重新装载、样本外预测、写回核对与评分，写出各轮模型、`predictions.jsonl` 与 `report.json`。退出码 0 为完成，2 为参数或输出目录不合法。程序拦截本进程的全部外网连接，并报告拦截次数与是否加载过大模型 SDK。

只跑表格路径时装 NumPy 即可。测试遇到缺依赖会跳过；设 `KQR_REQUIRE_ML=1` 时改为失败，供专门的离线检查使用。

## 支持情况

| 用途 | 做法 | 状态 |
|---|---|---|
| NumPy 线性分类与岭回归 | `kqr.learn.linear` | 已测 |
| PyTorch CPU，单进程与多进程读取 | `kqr.learn.torchdata` | 已测 |
| Arrow | `TabularBatch.to_arrow()` | 已测 |
| pandas、Polars、scikit-learn、LightGBM、XGBoost | 由 Arrow 或 `TabularBatch.x` 转入；树模型用 `style="tree"`，缺失为 NaN，类别为编号 | 未测 |
| GPU | 批次是普通张量，由训练代码自行搬移 | 未测 |

## 表格批次

- `TabularBatch` 把特征矩阵、样本键、分组与时刻分开，目标与权重在 `Targets`。键、分组与时刻不进特征矩阵。
- 定点整数在这里按登记位数换算。`linear` 写法填补中位数并标准化，另列缺失指示；`tree` 写法保留 NaN。
- 词表之外的类别走“未知”，与缺失分开。特征清单已冻结词表时用它，否则取训练段中出现过的取值。
- 同组样本合计一份权重，同一合约的七个时点不当作七份独立样本。

## 序列批次

- 形状为 `[样本, 时间, *轴, 通道]`，盘口保留方向与档位，预报保留时效，两队历史各成一条。有效步在前，填充在后。
- 每个格子有一个 `code`：填充、有观测、或具体缺失原因。未观测的格子 `x` 为零，只有 `observed` 为真时才是真实取值，模型须同时使用两者。
- `offset_ns` 是步的时刻减决策时刻，已发布的预报与赛程可以为正。`age_ns` 是决策时刻减可见时刻。
- 窗口由数据入口逐样本取定，这里只从末端截短（`Take`），不跨样本拼接。
- 多进程按样本键分片，各份互不重叠，合起来恰为全部。PyTorch 自身多线程，Linux 上请给 DataLoader 传 `multiprocessing_context="spawn"`，不用默认的 fork。打乱只许在训练段内，次序由种子、轮次与分片决定；换进程数会改变批次次序，因此也会改变训练结果。

## 拟合隔离

`Scope` 取自切分结果，给出一轮的训练样本与信息截止。预处理器、缩放与目标只接受其中的样本，混入别的即报错。篡改训练段之外的标签与特征后，模型版本逐位不变，由测试核对。校准与特征筛选若另写，也应先过 `Scope.require`。

## 模型与预测

- `Artifact` 保存特征版本、切分、预处理器、权重、种子、配置、提交与运行环境，重新装载时核对摘要。权重是 NumPy 数组，不用 pickle。同样输入重跑得到同一版本号，训练完成时刻另记。
- 自研模型只需给出与状态表次序相同的概率，或数值与分位数；网络、损失与训练循环由研究者控制。
- 推理入口是 `predictions.Predictor`：一组切片进，逐样本给出预测记录与共用接口的应答，单样本与批量相同，生成时间在模型算完之后才读。
- `predictions.rows` 写成 `PredictionRow`，`predictions.prediction` 接到 [`kqr.models.interface`](../src/kqr/models/interface.py)，评分沿用 `kqr.research`。
- 探索性训练的模型只能用于探索性样本。`Predictor` 不持有样本全集，写入前由保存一方调用 `PredictionRow.check`。
- 外部训练的预测用 `predictions.check` 入库：核对样本键、分组、快照、状态次序与方向、训练截止与生成时间，再用 `PredictionRow.check` 对照样本全集与请求。全集与请求由入库一方给出。没给出的样本记为放弃，留在覆盖分母里。一个样本含多个事件时，每个事件各有一行，按事件分次推理与入库。
- 二级模型的输入用 `predictions.stack`，只收折外预测。

## 限制

- 生成时间、训练完成时刻与训练名单由提交方声明，只能查出自相矛盾，不能证明真实。
- 拟合隔离是代码边界。同一进程内的代码仍可绕过，要求更高时标签目录应放在训练进程读不到的位置。
- 外网拦截只覆盖 Python 发起的连接，不是操作系统隔离。
- 不同处理器或库版本下，浮点结果可能在末位不同，版本号随之不同；运行环境已写进产物。
- 不含校准与特征筛选的现成实现，也没有只读工具（Harness）路径的对照，后者待该部分合入后补。
