"""轻量表格基线，只用 NumPy：softmax 线性分类与岭回归。用来打通训练与推理，不代表研究结论。

自研模型遵循同样四个方法即可：fit(x, y, weight)、predict(x)、state()、from_state(state)。
"""

from dataclasses import dataclass, field

import numpy as np


def _finite(x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ValueError("线性基线不接受缺失值，请用 linear 写法预处理")
    return np.column_stack([x, np.ones(len(x))])


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@dataclass
class SoftmaxLinear:
    classes: int
    l2: float = 1e-3
    iterations: int = 1000
    w: np.ndarray | None = field(default=None, repr=False)

    def fit(self, x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> "SoftmaxLinear":
        a, share = _finite(x), weight / weight.sum()
        once = np.eye(self.classes)[y]
        curve = (share[:, None] * a).T @ a
        rate = 1 / (0.5 * np.linalg.eigvalsh(curve)[-1] + self.l2)  # 损失曲率的上界，步长因此不会发散
        penalty = np.full((a.shape[1], 1), self.l2)
        penalty[-1] = 0  # 截距不收缩
        w = ahead = np.zeros((a.shape[1], self.classes))
        for k in range(self.iterations):
            grad = a.T @ (share[:, None] * (softmax(a @ ahead) - once)) + penalty * ahead
            new = ahead - rate * grad
            ahead = new + k / (k + 3) * (new - w)
            w = new
        self.w = w
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return softmax(_finite(x) @ self.w)

    def state(self) -> dict[str, np.ndarray]:
        return {"w": self.w}

    @classmethod
    def from_state(cls, state: dict[str, np.ndarray]) -> "SoftmaxLinear":
        return cls(state["w"].shape[1], w=state["w"])


@dataclass
class RidgeValue:
    l2: float = 1e-3
    w: np.ndarray | None = field(default=None, repr=False)

    def fit(self, x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> "RidgeValue":
        a, share = _finite(x), weight / weight.sum()
        penalty = np.full(a.shape[1], self.l2)
        penalty[-1] = 1e-12
        self.w = np.linalg.solve((share[:, None] * a).T @ a + np.diag(penalty), a.T @ (share * y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return _finite(x) @ self.w

    def state(self) -> dict[str, np.ndarray]:
        return {"w": self.w}

    @classmethod
    def from_state(cls, state: dict[str, np.ndarray]) -> "RidgeValue":
        return cls(w=state["w"])
