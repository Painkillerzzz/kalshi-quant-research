"""大模型的离线替身：只回放事先写定的作答，不联网，不需要凭据，也不依赖任何供应商的包。

它与真实的大模型模块走同一条核对：能力、外发许可、用量与耗时。记录里没有的请求会让整次运行停下，不改为在线调用。
"""

from __future__ import annotations

from collections.abc import Mapping

from kqr.modules.types import Amount, Context, Distribution, Frozen, Halt, ModuleSpec, Port, Received, Result, _need, digest


class SealedModel:
    """tape: 请求键 → {"probabilities": {状态: 概率}} 或 {"abstain": 原因}，另含 tokens 与 elapsed_ns。

    frozen 是提示与模型版本定下来的时刻，由宿主给出；不给时只能用于探索。
    """

    def __init__(self, params: Mapping[str, str], tape: Mapping[str, Mapping], frozen: Frozen | None = None):
        _need(set(params) == {"prompt"}, "sealed_model 须恰有参数 prompt")
        self._tape = {k: dict(v) for k, v in tape.items()}
        self.spec = ModuleSpec("sealed_model", "1", params, (Port("request", "features"),), "distribution", capabilities=("external",), provider="fixture", frozen=frozen, artifact_sha256=digest(self._tape))

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        key = tape_key(self.spec.params["prompt"], inputs["request"][0].envelope.payload.digest())
        if key not in self._tape:
            raise Halt("replay_missing")
        row = self._tape[key]
        spent = {"used": Amount(1, row["tokens"]), "elapsed_ns": row["elapsed_ns"]}
        if "abstain" in row:
            return Result.abstain(row["abstain"], **spent)
        return Result.ok(Distribution(ctx.subject.table_sha256, row["probabilities"]), **spent)


def tape_key(prompt: str, request_sha256: str) -> str:
    return digest([prompt, request_sha256])
