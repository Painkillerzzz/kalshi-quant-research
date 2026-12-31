"""在受限子进程内归并逐笔或重建报告。参数为 JSON：

mode: merge | record | build；batch: 排序批大小；nofile / fsize: 文件描述符与单文件字节上限；tmp: 临时目录。
单文件上限由内核强制，超出时写入失败，代替写满磁盘：两者都是写临时文件中途的 OSError。
"""

import functools
import json
import resource
import sys
import tempfile
from pathlib import Path

from helpers import PAIRS, trade_records

from kqr import build
from kqr.core.canonical import ListDigest
from kqr.ingest.segments import SegmentStore
from kqr.standard.trades import merge_trades

a = json.loads(sys.argv[1])
tempfile.tempdir = a["tmp"]
for kind, value in ((resource.RLIMIT_NOFILE, a.get("nofile")), (resource.RLIMIT_FSIZE, a.get("fsize"))):
    if value:
        resource.setrlimit(kind, (value, value))
batch = {"batch": a["batch"]} if a.get("batch") else {}

if a["mode"] == "record":
    with SegmentStore(Path(a["data"]), environment="synthetic") as s:
        for r in trade_records():
            s.append({k: r[k] for k in ("kind", "source", "connection_instance_id", "received_at_ns", "raw")})
        s.seal()
    Path(a["plan"]).write_text(json.dumps({"start_ns": 0, "end_ns": 10**9, "markets": {"SYN-M1": [[0, 10**9]]}}))
elif a["mode"] == "build":
    build.build = functools.partial(build.build, **batch)  # 命令行不提供批大小
    sys.exit(build.main(["--data-dir", a["data"], "--plan", a["plan"], "--out", a["out"]]))
else:
    m = merge_trades(trade_records, **batch)
    digests = []
    for _ in range(2):  # 事实可以重复读取，每次都相同
        facts = ListDigest()
        for key, fact in m.facts():
            facts.add([list(key), fact])
        digests.append(facts.hexdigest())
    assert digests[0] == digests[1] and facts.count == PAIRS - len(m.conflicts) // 2
    print(json.dumps({"facts": facts.count, "facts_sha256": facts.hexdigest(), "evidence": m.evidence_count, "evidence_sha256": m.evidence_sha256, "conflicts": len(m.conflicts)}))
