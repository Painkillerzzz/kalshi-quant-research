"""python -m kqr.structure 样例.json

只接受合成环境的输入，结果写标准输出。
"""

import argparse
import json
from pathlib import Path

from kqr.structure.load import load
from kqr.structure.scan import scan


def main() -> None:
    p = argparse.ArgumentParser(prog="kqr.structure")
    p.add_argument("example", type=Path)
    inputs = load(json.loads(p.parse_args().example.read_text(encoding="utf-8")))
    print(json.dumps(scan(**inputs), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
