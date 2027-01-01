"""表格基线接进同一份对照：同一批样本、同一切分、同一份冻结请求，训练与核对由 kqr.learn.launch 完成。须装可选依赖。

特征为切片的全部标量列，序列不用。映射状态只标明用途，不进模型。没有盘口等缺失由训练段的中位数填补并另给缺失列，
只有目标价缺失时放弃，与既有模型的放弃口径相同。
"""

import json
import time
from pathlib import Path

from kqr.data.store import Dataset
from kqr.learn.artifact import Artifact, runtime
from kqr.learn.launch import Launcher, Round, Run
from kqr.learn.linear import SoftmaxLinear
from kqr.learn.tabular import TabularPrep
from kqr.models.interface import ModelCard
from kqr.research.devset import Answers, Job
from kqr.samples.btc15m.develop import TABLE, Launch
from kqr.samples.btc15m.labels import SOURCE

STATES = ("yes", "no")
UNUSED = "mapping_status"


def fit(r: Round) -> tuple[Artifact, Run]:
    l2, prep = r.params["table_l2"], TabularPrep.fit(r.features, r.samples, r.scope)
    keep = [i for i, name in enumerate(prep.names) if not name.startswith(UNUSED)]
    model = SoftmaxLinear(len(r.states), l2=float(l2))
    r.tally.whole(r.targets.ids, r.targets.y, r.targets.weight)
    model.fit(prep.transform(r.samples).take(r.targets.ids).x[:, keep], r.targets.y, r.targets.weight)
    a = Artifact(
        model_id=f"btc15m-{TABLE}", output="settlement", states=r.states, unit="", feature_version=r.features.feature_version, fold=r.scope.fold, cutoff_ns=r.scope.cutoff_ns, scope_sha256=r.scope.digest(),
        training_digest=r.targets.digest, training_samples=len(r.targets.ids), snapshot_id=r.snapshot_id, seed=r.seed, config={"l2": l2, "iterations": model.iterations, "unused": UNUSED}, preps={"static": prep.to_json()},
        arrays=model.state(), code="kqr.samples.btc15m.table/1", environment=runtime(), ready_at_ns=time.time_ns(), exploratory=any(s.exploratory for s in r.samples),
    )  # fmt: skip
    return a, lambda slices: model.predict(prep.transform(slices).x[:, keep])


def fitter(root: Path) -> Launch:
    access = Dataset(root / "dataset", use="training")
    source = json.loads((root / "labels" / SOURCE).read_text(encoding="utf-8"))  # 已由对照入口核对过
    launch = Launcher(access, {r.sample.sample_id: r for r in access.universe()}, STATES, lambda s: (("yes", (s.terms[0].ticker,)), ("no", ())), {TABLE: fit}, f"{source['schema']}:{source['labels_sha256'][:16]}", required=("strike",))

    def answer(job: Job) -> tuple[Answers, ModelCard]:
        return launch(job)[TABLE], launch.results(job).artifacts[TABLE][job.fold.index].card()

    return answer
