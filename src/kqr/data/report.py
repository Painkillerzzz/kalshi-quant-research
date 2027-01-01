"""数据集的覆盖报告：应有多少样本、放弃多少、每项输入缺多少、各因什么。分母始终是样本全集。"""

from __future__ import annotations

from collections import Counter

from kqr.data.store import DAY_NS, Dataset


def coverage(d: Dataset) -> dict:
    rows = list(d.universe())
    features = {f.name: Counter() for f in d.features.features}
    sequences = {q.name: {"samples": Counter(), "steps": 0, "cells": Counter()} for q in d.features.sequences}
    for s in d.slices():
        for v in s.values:
            features[v.name][v.reason or "ok"] += 1
        for q in s.sequences:
            out = sequences[q.name]
            out["samples"][q.reason or "ok"] += 1
            out["steps"] += len(q.steps)
            out["cells"].update(r or "ok" for x in q.steps for r in x.reasons)
    return {
        "snapshot_id": d.snapshot_id, "content_sha256": d.manifest["content_sha256"], "feature_version": d.features.feature_version, "environment": d.manifest["manifest"]["environment"],
        "samples": len(rows), "selected": sum(r.selected for r in rows), "excluded": dict(sorted(Counter(r.excluded for r in rows if not r.selected).items())),
        "groups": len({r.group_id for r in rows}), "utc_days": len({r.sample.decision_time_ns // DAY_NS for r in rows}),
        "expected_by_source": dict(sorted(Counter(s for r in rows for s in r.expected_sources).items())),
        "features": {k: dict(sorted(v.items())) for k, v in features.items()},
        "sequences": {k: {"samples": dict(sorted(v["samples"].items())), "steps": v["steps"], "cells": dict(sorted(v["cells"].items()))} for k, v in sequences.items()},
    }  # fmt: skip
