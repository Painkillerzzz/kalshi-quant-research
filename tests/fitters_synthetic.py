"""隔离用例里的接入方代码，在子进程内执行。"""

import os
import socket
import sys
from pathlib import Path

from kqr.models.interface import ModelCard, Prediction, State


def predict(request, p):
    t = request.markets[0].ticker
    return Prediction.answer(request, card=ModelCard("m", "1", "raw", "f1", 0), states=(State("yes", p, (t,)), State("no", 1 - p), State("x", 0.0, abnormal=True)), intervals={t: (0.0, 1.0)}, interval_level=None, evidence_ids=())


def knowing(job, good=0.8):
    """与 test_devset.knowing 相同；那个模块要读仓库里的登记样例，隔离之后读不到。"""
    return {"model": {i: predict(r, good if int(r.event_ticker[1:]) % 2 else 1 - good) for i, r in job.questions.items()}, "half": {i: predict(r, 0.5) for i, r in job.questions.items()}}


def good(job):
    print("这行不应混进应答")
    return knowing(job)


def peek(job):
    """params 里给出要偷看的路径；读到了就写进概率，被拒则照常作答。"""
    for p in job.params["paths"].split("|"):
        try:
            os.listdir(p) if os.path.isdir(p) else Path(p).read_bytes()
        except PermissionError:
            continue
        raise AssertionError(f"读到了 {p}")
    return knowing(job)


def scribble(job):
    Path("here.txt").write_text("可写")
    for act in (lambda: Path(job.params["target"]).write_text("x"), lambda: os.truncate(job.params["target"], 0), lambda: os.remove(job.params["target"])):
        try:
            act()
        except PermissionError:
            continue
        raise AssertionError("改动了工作目录以外的文件")
    return knowing(job)


def dial(job):
    try:
        socket.create_connection(("127.0.0.1", int(job.params["port"])), timeout=5)
    except PermissionError:
        return knowing(job)
    raise AssertionError("连上了网络")


def leak_environment(job):
    assert "KQR_SECRET" not in os.environ
    return knowing(job)


def forged(job):
    return {"model": {i: predict(r, 0.5) for i, r in list(job.questions.items())[1:]}, "half": knowing(job)["half"]}


def crash(job):
    sys.exit(3)
