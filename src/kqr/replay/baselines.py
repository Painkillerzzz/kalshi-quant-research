"""两种基准策略。它们不看行情，用来检验链路本身，不代表任何研究结论。"""

from collections.abc import Mapping, Sequence

from kqr.replay.api import Decision, frozen


class NeverTrade:
    strategy_id, version = "never_trade", "1"
    config: Mapping = {}

    def decide(self, clock, state, account, params) -> Decision:
        return Decision.abstain("never_trade")


class FixedIntents:
    """在指定决策时刻给出预先写好的意图。时刻不在决策表上会被静默跳过，所以构造时即拒绝。"""

    strategy_id, version = "fixed_intents", "1"

    def __init__(self, plan: Mapping[int, Sequence[object]], decision_times: Sequence[int]):
        if missing := sorted(set(plan) - set(decision_times)):
            raise ValueError(f"固定意图的时刻不在决策表上: {missing}")
        self.plan = {t: tuple(frozen(i) for i in intents) for t, intents in sorted(plan.items())}
        self.config = frozen({str(t): intents for t, intents in self.plan.items()})

    def decide(self, clock, state, account, params) -> Decision:
        intents = self.plan.get(clock.now_ns)
        return Decision(intents) if intents else Decision.abstain("not_scheduled")
