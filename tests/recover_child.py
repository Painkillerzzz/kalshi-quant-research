"""以调用者身份重启存储，输出恢复后的状态。"""

import json
import sys
from pathlib import Path

from kqr.ingest.segments import SegmentStore

with SegmentStore(Path(sys.argv[1]), environment="synthetic") as s:
    rows = list(s.records())
    again = s.put_blob(b"same")  # 同一对象可再次落盘
    print(json.dumps({
        "raws": [r["raw"] for r in rows],
        "blobs_ok": all(s.blob(r["blob_sha256"]) == b"same" for r in rows) and s.blob(again) == b"same",
        "checkpoint": s.checkpoint("s"),
        "manifest": s.db.execute("SELECT * FROM raw_segments ORDER BY sha256").fetchall(),
        "adoptions": s.db.execute("SELECT * FROM adoptions").fetchall(),
        "left": [p.name for d in ("open", "sealed", "blobs") for p in (Path(sys.argv[1]) / d).iterdir() if d == "open" or p.suffix == ".tmp"],
    }))
