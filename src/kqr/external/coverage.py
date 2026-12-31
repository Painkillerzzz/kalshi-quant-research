"""外部数据的应有与实有对照。"""

from kqr.external.batches import Batch


def external_coverage(records, batches: list[tuple[tuple, Batch]], expected: dict, start_ns: int, end_ns: int) -> dict:
    """批次按前向录制计；观测按时段计，一个时段内至少收到一份即为覆盖。没有的如实列出，不省略。"""
    forward = {key: b for key, b in batches if b.visibility_tier == "V1"}
    planned = {key for key, _ in batches}
    out_batches = []
    for key in map(tuple, expected.get("batches", [])):
        b = forward.get(key)
        if b is None:
            status = "not_forward" if key in planned else "absent"
        else:
            status = "blocked" if b.blocked else "usable" if b.usable else "incomplete"
        out_batches.append({"batch": list(key), "status": status, "available_at_ns": b.available_at_ns if b else None, "missing": list(b.missing) if b else None})
    wanted = {t["path"]: t["interval_ns"] for t in expected.get("texts", [])}
    seen = {p: set() for p in wanted}
    for r in records:
        if r["kind"] == "external_text" and r["path"] in wanted and start_ns <= r["received_at_ns"] < end_ns:
            seen[r["path"]].add(r["received_at_ns"] // wanted[r["path"]])
    texts = []
    for path, step in sorted(wanted.items()):
        slots = range(start_ns // step, -(-end_ns // step))
        missing = [s for s in slots if s not in seen[path]]
        texts.append({"path": path, "slots": len(slots), "covered": len(slots) - len(missing), "missing_from_ns": [s * step for s in missing]})
    return {"batches": out_batches, "texts": texts}
