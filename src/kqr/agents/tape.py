"""封存与离线回放。工具回执随每次调用一起封存，回放时放回登记处。

每次调用按 turn.digest() 存一份。回放只读记录，没有记录即停下，不会改为在线调用；
记录里的完成时刻原样返回，缓存命中不会让答案提前可用。
"""

import json
from threading import Lock

from kqr.agents.receipts import Receipt, Receipts
from kqr.agents.types import Agent, AlreadySealed, Halt, MissingRecord, Reply, Turn, digest, flat

FIELDS = tuple(Reply.__dataclass_fields__)


class Tape:
    def __init__(self):
        self._rows: dict[str, dict] = {}
        self._claimed: set[str] = set()
        self._lock = Lock()

    def seal(self, turn: Turn, reply: Reply | None, error: str | None = None, receipts: tuple[Receipt, ...] = ()) -> None:
        row = {
            "turn": turn.digest(), "task_id": turn.task.task_id, "sample_id": turn.task.sample_id, "member_id": turn.member.member_id, "phase": turn.phase, "round": turn.round, "replica": turn.replica, "scope": turn.scope,
            "error": error, "reply": None if reply is None else {k: _plain(getattr(reply, k)) for k in FIELDS},
            "receipts": [flat(r) for r in receipts],
        }  # fmt: skip
        with self._lock:
            if row["turn"] in self._rows:
                raise AlreadySealed(_sealed(turn))
            self._rows[row["turn"]] = row

    def claim(self, turn: Turn) -> None:
        """判重与占用一步完成，同时到达的两次调用只有一次能继续。占用后不退回：调用可能已经发出。"""
        with self._lock:
            if turn.digest() in self._rows or turn.digest() in self._claimed:
                raise AlreadySealed(_sealed(turn))
            self._claimed.add(turn.digest())

    def get(self, turn: Turn) -> dict:
        try:
            return self._rows[turn.digest()]
        except KeyError:
            raise MissingRecord(f"没有 {turn.task.sample_id}/{turn.member.member_id} 第 {turn.round} 轮 {turn.phase} 的封存记录") from None

    def dumps(self) -> str:
        """逐行 JSON，附每行摘要。次序固定，与录制先后无关。"""
        rows = sorted(self._rows.values(), key=lambda r: (r["sample_id"], r["scope"], r["member_id"], r["replica"], r["round"], r["phase"], r["turn"]))
        return "".join(json.dumps(r | {"sha256": digest(r)}, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)

    @classmethod
    def loads(cls, text: str) -> "Tape":
        tape = cls()
        for line in text.removesuffix("\n").split("\n") if text else ():  # 不用 splitlines：答案中未转义的 U+2028 等也会被它当作换行
            row = json.loads(line)
            if row.pop("sha256", None) != digest(row) or row["turn"] in tape._rows:
                raise ValueError("封存记录被改动或重复")
            tape._rows[row["turn"]] = row
        return tape


class Recorder:
    """包在真实或合成的适配器外面，原样转交并封存。是否允许保存由调用方事先核对许可。"""

    def __init__(self, agent: Agent, tape: Tape, receipts: Receipts):
        self._agent, self._tape, self._receipts = agent, tape, receipts

    def act(self, turn: Turn) -> Reply:
        self._tape.claim(turn)  # 先占用再调用
        try:
            reply = self._agent.act(turn)
        except Halt:
            raise
        except Exception as e:
            self._tape.seal(turn, None, type(e).__name__, self._receipts.of(turn))
            raise
        self._tape.seal(turn, reply, receipts=self._receipts.of(turn))
        return reply


class Sealed:
    """离线替身：只从记录作答。"""

    def __init__(self, tape: Tape, receipts: Receipts):
        self._tape, self._receipts = tape, receipts

    def act(self, turn: Turn) -> Reply:
        row = self._tape.get(turn)
        for r in row["receipts"]:
            self._receipts.restore(Receipt(**r))
        if row["reply"] is None:
            raise type(row["error"], (Exception,), {})("封存的适配器错误")
        return Reply(**row["reply"])


def _sealed(turn: Turn) -> str:
    return f"{turn.task.sample_id}/{turn.member.member_id} 这次调用已封存或正在进行"


def _plain(value):
    """映射与序列转为普通类型，数字保持原样以便精确还原。"""
    return json.loads(json.dumps(value, default=lambda v: dict(v) if hasattr(v, "keys") else flat(v), ensure_ascii=False))
