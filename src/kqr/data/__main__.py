"""python -m kqr.data synthetic 域 --out 目录    生成一份合成数据集与标签
python -m kqr.data report 数据集目录            核对全部摘要并给出覆盖报告
python -m kqr.data compare 甲 乙                比较两份数据集的切片内容，不同时退出码为 1

不访问网络，不需要密钥。输出目录已存在时失败；其中 dataset 为决策侧内容，labels 为标签，二者应分开授权。
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

from kqr.data.manifest import License
from kqr.data.report import coverage
from kqr.data.store import Dataset, write
from kqr.data.synthetic import DOMAINS, manifest, opener, world
from kqr.data.vault import write_labels
from kqr.data.view import build


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kqr.data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("synthetic")
    a.add_argument("domain", choices=DOMAINS)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--size", type=int, default=6)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--jobs", type=int, default=1)
    r = sub.add_parser("report")
    r.add_argument("dataset", type=Path)
    r.add_argument("--licenses", type=Path, help="现行许可登记，JSON：来源到各用途状态与依据；非合成数据必填")
    b = sub.add_parser("compare")
    b.add_argument("first", type=Path)
    b.add_argument("second", type=Path)
    args = p.parse_args(argv)
    if args.command == "synthetic":
        w = world(args.domain, size=args.size, seed=args.seed)
        m = manifest(w, args.domain, seed=args.seed)
        args.out.mkdir(parents=True)
        slices = build(w.universe, partial(opener, args.domain, args.size, args.seed), m.snapshot_id, jobs=args.jobs)
        write(args.out / "dataset", m, w.extractor.features, w.universe, slices)
        out = write_labels(args.out / "labels", w.labels, w.targets) | {"dataset": str(args.out / "dataset")}
    elif args.command == "report":
        now = args.licenses and (lambda: {k: License(**v) for k, v in json.loads(args.licenses.read_text(encoding="utf-8")).items()})
        out = coverage(Dataset(args.dataset, licenses=now))
    else:
        one, two = ({s.sample.sample_id: s.content_sha256() for s in Dataset(x).slices()} for x in (args.first, args.second))
        out = {"same": sum(two.get(k) == v for k, v in one.items()), "changed": sum(k in two and two[k] != v for k, v in one.items()), "only_first": len(one.keys() - two.keys()), "only_second": len(two.keys() - one.keys())}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return int(args.command == "compare" and any(v for k, v in out.items() if k != "same"))


if __name__ == "__main__":
    sys.exit(main())
