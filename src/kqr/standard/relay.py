"""全市场生命周期消息由专门的连接统一接收时，判定如何转记、如何核验。

录制端只转记它当时认为可信的判定；重建不以转记本身为证，必须找到所指的原帧。
"""

from collections.abc import Callable

from kqr.core.canonical import loads

LIFECYCLE = "market_lifecycle_v2"
DETERMINATIONS = ("determined", "settled")  # 说明市场已有结论的生命周期消息
RELAYED = "lifecycle_relayed"


def frame_key(msg: dict) -> tuple[int | None, int | None]:
    """帧的 (sid, seq)。官方规定两者都是不小于 1 的整数，缺一、越界或类型不对即为 (None, None)。布尔值不算整数。"""
    key = msg.get("sid"), msg.get("seq")
    return key if all(type(x) is int and x >= 1 for x in key) else (None, None)


def claim(rec: dict, msg: object) -> tuple | None:
    """一条原帧所作的判定：(连接, sid, seq, 市场)。不是判定为空。

    没有合格的键时 sid 与 seq 为空：无法判重，也就无从得知有没有矛盾，这种判定一律不能证明收盘。录制、当时的盘口与事后重算都用这一条。
    """
    body = msg.get("msg") if isinstance(msg, dict) and msg.get("type") == LIFECYCLE else None
    if not isinstance(body, dict) or body.get("event_type") not in DETERMINATIONS:
        return None
    market = body.get("market_ticker")
    if not isinstance(market, str) or not market.strip():
        return None
    return rec["connection_instance_id"], *frame_key(msg), market


def claim_in(rec: dict) -> tuple | None:
    """同 claim，绝大多数帧不必解析。"""
    raw = rec["raw"]
    if not any(f'"{x}"' in raw for x in DETERMINATIONS) and "\\u" not in raw:
        return None
    try:
        return claim(rec, loads(raw))
    except ValueError:
        return None


def pointed(origin: dict, market: str) -> tuple:
    return origin.get("connection_instance_id"), origin.get("sid"), origin.get("seq"), market


class Determinations:
    """按到达次序读专门连接的每一帧，给出此刻的判定与撤回。录制端与“当时的盘口”共用，只用已到达的内容。

    同一 (连接, sid) 的序号递增，超过此前最大值的帧不可能与更早的同键，因此不必记住全部的键，只记住有用的判定与最大序号。
    序号没有增长的帧，不论什么消息类型：与记住的判定逐字相同是重送，不起作用；内容不同则双方都不能作证；
    记不得同键的前一帧时无从核对，这一帧也不能作证。因此没有会因容量而失效的缓存。
    没有合格键的判定同样不能作证，也不影响别的判定。
    """

    def __init__(self, keep: Callable[[str], bool] = lambda market: True):
        self._keep = keep  # 只记住这些市场的判定，其余的没有人用
        self._highest: dict[tuple, int] = {}
        self._kept: dict[tuple, tuple] = {}  # (连接, sid, seq) → (摘要, 市场, 采集序号)
        self._standing: dict[int, tuple] = {}  # 采集序号 → 仍可作证的判定

    def read(self, rec: dict, msg: object) -> list[tuple[str, str]]:
        """[(said 或 withdrawn, 市场)]"""
        if not isinstance(msg, dict):
            return []
        said, (sid, seq) = claim(rec, msg), frame_key(msg)
        market = said[3] if said and self._keep(said[3]) else None
        if sid is None:
            return [("withdrawn", market)] if market else []
        stream = rec["connection_instance_id"], sid
        key = *stream, seq
        if stream in self._highest and seq <= self._highest[stream]:
            first = self._kept.get(key)
            if first and first[0] == rec["raw_sha256"]:
                return []
            if first:
                self._standing.pop(first[2], None)
            return [("withdrawn", m) for m in sorted({market, first[1] if first else None} - {None})]
        self._highest[stream] = seq
        if market:
            self._kept[key] = rec["raw_sha256"], market, rec["ingest_seq"]
        if market is None:
            return []
        self._standing[rec["ingest_seq"]] = said
        return [("said", market)]

    def proves(self, rec: dict) -> bool:
        """转记所指的原帧是否已经收到、内容相符且没有矛盾。"""
        return self._standing.get(rec["origin"].get("ingest_seq")) == pointed(rec["origin"], rec["market_ticker"])


class Audit:
    """事后核验全部转记。记录可以分段汇总后再送入，次序须与采集次序一致。"""

    def __init__(self):
        self._opened: dict[str, int] = {}
        self._claims: dict[int, tuple] = {}  # 采集序号 → (判定, 引用)
        self._relays: list[dict] = []

    def saw(self, rec: dict) -> None:
        if rec["kind"] == "ws_frame":
            if rec.get("connection_instance_id") in self._opened and (said := claim_in(rec)):
                self.claimed(rec["ingest_seq"], said, rec["raw_ref"])
        elif rec["kind"] == "feed_open":
            self._opened[rec["connection_instance_id"]] = rec["ingest_seq"]
        elif rec["kind"] == "ws_event" and rec.get("event") == RELAYED and rec["state"] == "said":
            self._relays.append({k: rec[k] for k in ("raw_ref", "ingest_seq", "market_ticker", "origin")})

    def claimed(self, at: int, said: tuple, ref: str) -> None:
        if self._opened.get(said[0], at) < at:
            self._claims[at] = said, ref

    def unproven(self, conflicts: set) -> dict[str, str]:
        """{转记的引用: 原因}。原帧所在的段损坏时同样找不到，不能认证。"""
        out = {}
        for r in self._relays:
            at = r["origin"].get("ingest_seq")
            said, ref = self._claims.get(at, (None, None))
            if said is None or at >= r["ingest_seq"]:
                out[r["raw_ref"]] = "origin_missing"
            elif said[1] is None:
                out[r["raw_ref"]] = "origin_unnumbered"
            elif said != pointed(r["origin"], r["market_ticker"]):
                out[r["raw_ref"]] = "origin_mismatch"
            elif ref in conflicts:
                out[r["raw_ref"]] = "origin_conflict"
        return out
