"""核对模型接入用例的 JUnit 报告：每组都须有用例实跑，且全部没有跳过、失败或错误。用法: python tools/ml_report.py 报告 组…"""

import collections
import sys
import xml.etree.ElementTree as E


def problems(path, groups):
    """返回 ({组: 实跑数}, [问题])。总数够不代表每组都在，所以逐组核对。"""
    ran, bad = collections.Counter(), []
    for case in E.parse(path).iter("testcase"):
        group = case.get("classname", "").split(".")[1:2]
        name = group[0].removeprefix("test_learn_") if group else ""
        if name not in groups:
            bad.append(f"不认识的用例 {case.get('classname')}::{case.get('name')}")
        elif any(case.find(k) is not None for k in ("skipped", "failure", "error")):
            bad.append(f"没有通过 {name}::{case.get('name')}")
        else:
            ran[name] += 1
    return {g: ran[g] for g in groups}, bad + [f"{g} 组没有实跑的用例" for g in groups if not ran[g]]


if __name__ == "__main__":
    counts, found = problems(sys.argv[1], sys.argv[2:])
    print("模型接入用例:", sum(counts.values()), counts)
    if found or not counts:
        sys.exit("\n".join(found) or "没有给出用例组")
