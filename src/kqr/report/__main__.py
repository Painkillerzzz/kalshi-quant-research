"""生成本地只读看板：PYTHONPATH=src python -m kqr.report --demo --out <新目录>

只读输入，只写一个新目录，不联网，不启动服务，不需要密钥。
"""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from kqr.report import demo, pages
from kqr.report.html import PAGES
from kqr.report.inputs import ENVIRONMENTS, VERSION, InputRejected, check_quality, check_section

TITLES = dict(PAGES)


def render(quality=None, quality_environment=None, sections=None) -> dict[str, str]:
    sections = sections or {}
    out = pages.collection(check_quality(quality), quality_environment) if quality is not None else pages.empty("index", TITLES["index"])
    for name, s in sections.items():
        if isinstance(s, dict) and s.get("schema_version") == VERSION and s.get("source") is not None:
            raise InputRejected(f"{name} 是转换后的副本，来源无从核对；请直接给出原件，由看板转换并记下摘要")
    for name, page in (("replay", pages.replay), ("model", pages.model), ("account", pages.account)):
        out |= page(check_section(name, sections[name])) if name in sections else pages.empty(name, TITLES[name])
    return out


def _target(out: Path, synthetic: bool) -> Path:
    if os.path.lexists(out):
        raise InputRejected("输出目录已存在，不覆盖")
    parent = out.absolute().parent.resolve(strict=True)
    if not synthetic and any((p / ".git").exists() for p in (parent, *parent.parents)):
        raise InputRejected("非合成数据的报告不能写进 Git 工作区")
    return parent / out.name


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="生成本地只读看板")
    p.add_argument("--quality", type=Path, help="kqr.build 的输出")
    p.add_argument("--quality-environment", choices=ENVIRONMENTS, help="该录制的环境，与 --quality 同时给出")
    for name in ("replay", "model", "account"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--demo", action="store_true", help="未给出的输入用合成数据补齐，页面有明显标注")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    if (a.quality is None) != (a.quality_environment is None):
        p.error("--quality 与 --quality-environment 必须同时给出")
    try:
        read = lambda path: json.loads(path.read_text(encoding="utf-8"))  # noqa: E731
        sections = {k: read(getattr(a, k)) for k in ("replay", "model", "account") if getattr(a, k)}
        quality, environment = (read(a.quality), a.quality_environment) if a.quality else (None, None)
        if a.demo:
            sections = {k: getattr(demo, k)() for k in ("replay", "model", "account")} | sections
            if quality is None:
                quality, environment = demo.quality(), "synthetic"
        if quality is None and not sections:
            p.error("至少给出一份输入，或使用 --demo")
        files = render(quality, environment, sections)
        used = {s["environment"] for s in sections.values()} | ({environment} if quality is not None else set())
        out = _target(a.out, used == {"synthetic"})
        tmp = out.with_name(f".{uuid.uuid4()}.tmp")  # 写齐后一次改名，中断不会留下半份看板
        tmp.mkdir()
        for name, body in files.items():
            (tmp / name).write_text(body, encoding="utf-8")
        tmp.rename(out)
    except (ValueError, OSError) as e:
        print(f"生成中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(out / "index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
