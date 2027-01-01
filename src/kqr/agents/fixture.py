"""离线替身成员：结果由请求内容与给定函数决定，不联网，不是任何真实模型。"""

from collections.abc import Callable, Mapping

from kqr.agents.aggregate import vote
from kqr.agents.types import ANSWER, CHALLENGE, OK, Reply, Turn


class FixtureAgent:
    """estimate 由任务得出各状态概率；修订时按 pull 的比例向可见同伴的均值靠拢。"""

    def __init__(self, estimate: Callable[[Turn], Mapping[str, float]], *, latency_ns: int, pull: float = 0.0):
        if not 0 <= pull <= 1 or latency_ns < 0:
            raise ValueError("耗时须非负，靠拢比例在 0 到 1 之间")
        self._estimate, self._latency, self._pull = estimate, latency_ns, pull

    def act(self, turn: Turn) -> Reply:
        cite = sorted(turn.task.request.evidence_ids)[:1]
        if turn.phase == CHALLENGE:
            mine = vote(turn.own) if turn.own else None
            payload = {"challenges": [{"target": p.alias, "point": "所选状态与我的不同", "evidence_ids": cite} for p in turn.peers if p.statement and vote(p.statement) != mine]}
        else:
            p = dict(self._estimate(turn) if turn.phase == ANSWER or turn.own is None else turn.own.probabilities)
            peers = [x.statement.probabilities for x in turn.peers if x.statement and x.statement.probabilities]
            if turn.phase != ANSWER and peers:
                p = {k: (1 - self._pull) * v + self._pull * sum(q[k] for q in peers) / len(peers) for k, v in p.items()}
            payload = {"probabilities": p, "evidence_ids": cite}
        return Reply(turn.digest(), OK, payload, turn.opens_at_ns, turn.opens_at_ns + self._latency, model_version=turn.member.model_version, cost_micro_usd=0)
