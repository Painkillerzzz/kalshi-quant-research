"""KXBTC15M 研究样本的命令行。目前只接合成输入；真实输入须在授权环境另接，不在公开仓库。

  PYTHONPATH=src python -m kqr.samples.btc15m build --out <新目录> [--quarters 12] [--seed 1]
  PYTHONPATH=src python -m kqr.samples.btc15m check --root <目录>

退出码：0 完成；1 输入或目录不可用，没有留下半成品。
"""

import argparse
import json
import sys
from pathlib import Path

from kqr.samples.btc15m import dataset, synthetic
from kqr.samples.btc15m.slices import Spec


def main(argv=None) -> int:
    a = argparse.ArgumentParser(prog="python -m kqr.samples.btc15m", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="构建合成样本")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--quarters", type=int, default=len(synthetic.SCENARIOS))
    b.add_argument("--seed", type=int, default=1)
    c = sub.add_parser("check", help="核对目录与清单")
    c.add_argument("--root", type=Path, required=True)
    args = a.parse_args(argv)
    try:
        if args.command == "check":
            m = dataset.verify(args.root)
        else:
            if args.quarters < 1:
                raise ValueError("刻钟数须为正")
            w = synthetic.world(args.quarters, args.seed)
            origin = {"kind": "synthetic", "seed": args.seed, "quarters": args.quarters, "license": "不适用：全部由程序生成", "tier": "V2（模拟）"}
            m = dataset.write(args.out, w.source(), w.plan, w.results, Spec(), origin=origin)
    except (OSError, ValueError) as e:
        print(f"失败: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"environment": m["environment"], "definition": m["definition"], "files": {k: v["rows"] for k, v in m["files"].items()}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
