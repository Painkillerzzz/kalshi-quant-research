"""python -m kqr.llm：合成示例，不联网、不需要凭据。演示工具循环、外发拒绝与支出上限为零。"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from kqr.core.visibility import Fact, FactTable
from kqr.llm.budget import Budget, Caps, Price
from kqr.llm.gate import Gate
from kqr.llm.ledger import Ledger
from kqr.llm.policy import Egress, Policy, Scope
from kqr.llm.replay import Scripted
from kqr.llm.tools import latest
from kqr.llm.types import GenerationRequest, Limits, Message, ModelRef, Question, Text, ToolCall
from kqr.llm.wire import Reply

STATION = ("synthetic", "forecast", "SYN")
FACTS = FactTable([Fact(STATION, (1,), {"high": 71}, "syn-run-1", 90, "V1", 90), Fact(STATION, (2,), {"high": 64}, "syn-run-2", 150, "V1", 150)])
TOOL = latest("forecast", "合成天气预报的最新一批", "syn:weather", {"SYN": STATION}, ("high",))
SCOPE = Scope(frozenset({"forecast"}), frozenset({"syn:weather"}), frozenset({"syn:weather.high"}))
MODEL = ModelRef("anthropic", "示例模型")


@dataclass(frozen=True)
class View:
    now_ns: int = 100

    def as_of(self, entity, *, max_age_ns, min_tier="V2"):
        return FACTS.as_of(entity, self.now_ns, max_age_ns=max_age_ns, min_tier=min_tier)


def respond(request: GenerationRequest) -> Reply:
    """先查工具，再按查到的预报作答。"""
    if request.messages[-1].role != "tool":
        return Reply(calls=(ToolCall("c1", "forecast", '{"subject":"SYN"}'),))
    row = json.loads(request.messages[-1].parts[0].content)["rows"][0]
    p = 0.7 if row["high"] > 70 else 0.3
    return Reply(text=json.dumps({"probabilities": {"s0": p, "s1": 1 - p}, "abstain_reason": None, "evidence_ids": [row["evidence_id"]], "rationale": "合成依据"}, ensure_ascii=False))


def ask(title: str, model: ModelRef, caps: Caps, ledger: Ledger | None = None, **rules) -> None:
    policy = Policy(llm_enabled=True, harness_enabled=True, experiment=SCOPE, tasks={"demo": SCOPE}, agents={"single": SCOPE}, **rules)
    ticks = iter(range(101, 10**6))
    log = []
    gate = Gate(policy, dict.fromkeys(("synthetic", "online"), lambda: Scripted(respond, lambda: next(ticks))), Budget(caps, caps), log.append, lambda: next(ticks), lambda ns: None,
                tools=(TOOL,), views=lambda request: View(), prices={(MODEL.provider, MODEL.model_id): Price(1, 1)}, ledger=ledger)  # fmt: skip
    question = Question("SYN", "最高温高于 70", "synthetic-1", 10**6, ("yes", "no"))
    r = gate.predict(GenerationRequest(
        title, "demo", "syn-1", "synthetic", 100, 100, 10**5, model, (Message("user", (Text("请预测", ("syn:prompt",)),)),), "demo-1", "syn", policy.digest(),
        question=question, tools=(TOOL.spec,), limits=Limits(max_tool_rounds=1, max_tool_calls=1, max_cost_microusd=10**9),
    ))  # fmt: skip
    print(f"{title}: {r.status} {r.forecast.probabilities if r.forecast else r.reason} 证据 {[e for e, _ in r.tool_evidence]} 审计 {[json.loads(x)['kind'] for x in log]}")


def main() -> int:
    caps = Caps(requests=10, tokens=10**6)
    ask("合成工具循环", ModelRef("fixture", "syn"), caps)
    ask("来源未获准外发", MODEL, caps, mode="online", online_models=frozenset({(MODEL.provider, MODEL.model_id)}))
    allowed = Egress(frozenset({"syn:prompt"}), frozenset({("syn:prompt", MODEL.provider)}))
    with TemporaryDirectory() as folder:
        ask("支出上限为零", MODEL, caps, Ledger(Path(folder) / "llm.db", lambda sources: True, create=True), mode="online", online_models=frozenset({(MODEL.provider, MODEL.model_id)}), egress=allowed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
