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
- 落盘数据集可按列读取：`SliceDataset(..., columnar=True)` 或 `kqr.learn.columns.stream`，批次与逐个切片逐位相同，快得多。拟合预处理器仍逐个读取。
- 打乱的次序由读取方式决定，训练结果随之不同。逐个读取是在 `buffer` 个样本的缓冲内滚动抽取；按列读取是分段打乱，每段取不超过 `buffer` 的最大整批倍数（批大小 3、`buffer` 为 7 时每段 6 个），段内随机、段间不混，`buffer` 小于批大小即报错。`SliceDataset.config()` 给出这些设置，须写进 `Artifact.config`；读取进程数也影响次序，由调用方一并记录。
- 训练（打乱或给出目标）只收以 `use="training"` 打开的数据集，仅准许本地研究的来源由数据入口拒绝。现行许可在读入每段（逐个读取时每 256 个样本）时核对，打乱与逐个读取还在每个小批交出前再核对，撤回后下一个小批就不再给出。已交出的批次，以及读取进程已预取的批次，无法收回。预处理器的 `fit` 只收切片，不知道数据以何种用途打开，须由调用方取自同一个训练数据集。
- 多进程按样本键分片，各份互不重叠，合起来恰为全部。PyTorch 自身多线程，Linux 上请给 DataLoader 传 `multiprocessing_context="spawn"`，不用默认的 fork。打乱只许在训练段内，次序由种子、轮次与分片决定；换进程数会改变批次次序，因此也会改变训练结果。

## 拟合隔离

`Scope` 取自切分结果，给出一轮的训练样本与信息截止。预处理器、缩放与目标只接受其中的样本，混入别的即报错。篡改训练段之外的标签与特征后，模型版本逐位不变，由测试核对。校准与特征筛选若另写，也应先过 `Scope.require`。

只读本轮样本还不够：别的轮次拟合的均值、填充值与词表会带入未来信息，同一批样本修订前后的统计量也不能混用，而样本键不含快照，名单相同看不出修订。因此两个预处理器与目标都记下训练范围、快照与特征版本（`training.Source`），拟合与取目标时混有两份快照即报错。训练装载（给出目标或打乱，逐个与按列相同）在第一批之前核对它们与读取端三项全部相同，逐个读取时还核对每个切片的快照。`Artifact` 要求内置的每个预处理器记录与自身三项相同，不符或缺失即报错，重新装载时同样核对。

不支持复用更早一轮或另一份快照的拟合，数据修订后须重新拟合。推理不受此限，留出样本与之后的快照本来就用训练期的预处理器处理。目标的快照取自特征切片；标签取自哪一版标签库没有记录，由开发集与实验登记负责。自行调用 `Collator` 或 `TabularPrep.transform` 训练时没有装载器把关，由 `Artifact` 兜底。

## 模型与预测

- `Artifact` 保存特征版本、切分、预处理器、权重、种子、配置、提交与运行环境，重新装载时核对摘要。权重是 NumPy 数组，不用 pickle。同样输入重跑得到同一版本号，训练完成时刻另记。
- 自研模型只需给出与状态表次序相同的概率，或数值与分位数；网络、损失与训练循环由研究者控制。
- 推理入口是 `predictions.Predictor`：一组切片进，逐样本给出预测记录与共用接口的应答，单样本与批量相同，生成时间在模型算完之后才读。
- `predictions.rows` 写成 `PredictionRow`，`predictions.prediction` 接到 [`kqr.models.interface`](../src/kqr/models/interface.py)，评分沿用 `kqr.research`。
- 探索性训练的模型只能用于探索性样本。`Predictor` 不持有样本全集，写入前由保存一方调用 `PredictionRow.check`。
- 外部训练的预测用 `predictions.check` 入库：核对样本键、分组、快照、状态次序与方向、训练截止与生成时间，再用 `PredictionRow.check` 对照样本全集与请求。全集与请求由入库一方给出。没给出的样本记为放弃，留在覆盖分母里。一个样本含多个事件时，每个事件各有一行，按事件分次推理与入库。
- 二级模型的输入用 `predictions.stack`，只收折外预测。每行都对照目标切片核对快照、特征版本、分组、决策时刻、探索标记、事件与请求，并对照冻结的切分（`training.Split`）核对折号、分组、测试段与训练截止。列在 `Base.columns` 中事先冻结，整列弃权也保持原宽度。
- 同一样本在各基模型中须预测同一事件，放弃的行也一样；各模型的请求可以取不同的特征子集，不要求请求摘要相同。
- 二级输入还须给出各折的 `Artifact`，外部模型给 `Trained` 训练登记，用来核对训练名单与训练所用快照；行内声明正确而名单不符的一律拒绝。两者都没有的只能用于探索性样本。
- 入库与二级输入都核对模型的训练用途：`Artifact.exploratory` 或 `Trained.exploratory` 为真，或 `Trained` 未登记用途（`None`），都不能用于正式样本，与行内怎样声明无关。登记为正式须写明依据。登记由我方按发出的训练数据填写，照抄对方声明就失去意义。
- 入库与二级输入都按模型登记的输出定义核对：特征版本、预测目标、状态次序与数值单位须与行、列一致，外部模型也一样。版本相符只说明用的是哪个模型，查不出导出时两列写反。次序不同的须由模型自己改好重新导出，不代为重排。分位水平没有写进登记，只与冻结的列核对。
- 前向预测的就绪时刻须等于登记的 `ready_at_ns`，不采信行内自报；外部模型没有可核对的就绪登记就不能标为前向。折外行的折号须等于登记的折号，生成时刻不得早于训练截止。模型版本不含完成时刻，同一版本在别的时间重训，不影响事后与折外预测。
- 一个样本含多个事件时，入库与二级输入都按事件分次调用，混在一起即报错。

## 开发集

`kqr.learn.launch.Launcher` 就是 `kqr.research.devset.describe` 所需的 `launch`。每轮为每个名称训练一个模型，逐题返回 `Prediction` 或 `Abstention`，概率评分与执行回放可用同一批答案。

- 训练时只读本轮训练样本的切片，全部训练完才读待答样本的。它不持有归档与标签，标签只从 `Job.training` 来。
- 训练函数收 `Round`，返回 `Artifact` 与推理函数；模型的折号、截止、训练名单、标签摘要或快照与本轮不符即报错。`table` 是现成的表格基线，只用标量特征。
- 作废、按比例结算等不在状态表内的结果不作训练目标。
- `required` 列出缺了就不作答的特征，放弃原因写作 `missing:特征名:原因`，这类训练样本也不用作目标。其余缺失由训练段填补并另给掩码列。
- 跑完后 `artifacts`、`rows`、`splits()` 可直接交给 `predictions.stack`。
- 验证段暂不用于选参或早停。

## 限制

- 生成时间、训练完成时刻与训练名单由提交方声明，只能查出自相矛盾，不能证明真实。
- 拟合隔离是代码边界。同一进程内的代码仍可绕过，要求更高时标签目录应放在训练进程读不到的位置。
- 外网拦截只覆盖 Python 发起的连接，不是操作系统隔离。
- 不同处理器或库版本下，浮点结果可能在末位不同，版本号随之不同；运行环境已写进产物。
- 不含校准与特征筛选的现成实现，也没有只读工具（Harness）路径的对照，后者待该部分合入后补。

## 源码对照

检索范围是 PyPI 上发布的表格预处理、时序批次与数据装载库，按发布包内的源码阅读，没有复制代码，也没有新增依赖。

| 上游（固定版本、许可证） | 读过的源码 | 借鉴 | 未采用与原因 | 我们的改进与反例 |
|---|---|---|---|---|
| scikit-learn 1.10.0，BSD-3-Clause | `sklearn/preprocessing/_data.py` 的 `StandardScaler.partial_fit`，`sklearn/utils/extmath.py` 的 `_incremental_mean_and_var`，`sklearn/impute/_base.py`，`sklearn/preprocessing/_encoders.py` | 缺失不参与统计、另列缺失指示、未知类别可放行 | 浮点增量更新的结果随分批与行序变化，模型版本号无法稳定 | 精确累计或先排序再求和。实测同一 2000×1 数据按每批 7、64、2000 个拟合，上游得到三组末位不同的均值与标准差，倒序也不同。我们换行序、换分批得到同一摘要（`test_learn_tabular.py`、`test_learn_sequences.py`）。上游 `handle_unknown="ignore"` 把未知类别编码成全零，我们另设“未知”列，与缺失分开 |
| GluonTS 0.17.0，Apache-2.0 | `gluonts/transform/feature.py` 的 `AddObservedValuesIndicator` | 缺失填零并附观测掩码 | 掩码只有有、无两种，看不出是停牌、无档位还是未采集 | 每格另给原因编号，填充、真实零与各种缺失互不相同 |
| pytorch-forecasting 1.8.0，MIT | `pytorch_forecasting/data/timeseries/_timeseries.py` 的索引构建与 `_collate_fn` | 变长窗口、尾部填充、附长度 | 由整张表在装载时切窗口，不核对每步何时可见；填充值与真实零相同，只能靠长度区分 | 窗口由数据入口按决策时刻取定，这里只截短；另给每步的可见龄期 |
| PyTorch 2.16.0，BSD 类许可 | `torch/utils/data/dataset.py` 的 `IterableDataset`，`torch/utils/data/distributed.py` 的 `DistributedSampler` | 按进程分片 | 后者为凑齐各份会重复或丢弃样本。实测 10 个样本分 3 份，默认得 12 个（2 个重复），`drop_last=True` 只剩 9 个 | 按样本键分片，各份互不重叠，合起来恰为全部（`test_learn_torch.py`） |
| datasets（Hugging Face）5.2.0，Apache-2.0 | `datasets/formatting/formatting.py` 的 `_arrow_array_to_numpy`，`datasets/iterable_dataset.py` 的 `BufferShuffledExamplesIterable` | 按列直接转数组，缓冲区内打乱 | 含空值的整数列由 Arrow 直接转成浮点，空值变 NaN，原因丢失，大整数先舍入一次 | 空值先填零另记原因，再按位数换算，超过 2^53 的整数逐个精确相除。按列与逐个切片逐位相同（`test_learn_columns.py`） |
