"""把既有 KXBTC15M 模型登记为策略模块。模型与请求都不改，答案与直接调用相同。"""

from collections.abc import Iterable

from kqr.models.interface import PredictionRequest, ProbabilityModel
from kqr.modules.adapters import ModelModule
from kqr.modules.graph import Registry
from kqr.modules.types import Frozen, StateDef


def states(request: PredictionRequest) -> tuple[StateDef, ...]:
    """指数缺失按规则支付 NO，并入 no。"""
    (market,) = request.markets
    return StateDef("yes", (market.ticker,)), StateDef("no"), StateDef("abnormal", abnormal=True)


def register(registry: Registry, models: Iterable[ProbabilityModel], frozen: Frozen | None) -> None:
    """标识与版本取自模型卡；版本含全部参数与波动分界，改动即是另一个版本。frozen 为空表示冻结时刻未知，只能用于探索。"""
    for model in models:
        registry.add(model.card.model_id, model.card.model_version, lambda params, model=model: ModelModule(model, params, frozen=frozen))
