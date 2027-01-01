"""只读容器与数组：留存的模型与结果交给多方读取，任何一方都改不动。

防的是无意改动，不防刻意调用 dict.__setitem__ 或访问私有属性。深拷贝与序列化后仍只读。
"""

from collections.abc import Mapping

import numpy as np


def _refuse(*_, **__):
    raise TypeError("这份内容只读，请另建副本再改")


class Fixed(dict):
    """只读字典，可照常比较、序列化与深拷贝。"""

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self):
        return Fixed, (dict(self),)


class Arrays(Mapping):
    """名称到数组。只留字节、类型与形状，每次读取都新建数组头，元素不复制。

    共用一个数组头时，读者不写任何元素也能就地改掉形状或类型。
    """

    def __init__(self, arrays: Mapping[str, np.ndarray]):
        self._kept = dict(arrays._kept) if isinstance(arrays, Arrays) else {k: _keep(x) for k, x in arrays.items()}

    def __getitem__(self, name: str) -> np.ndarray:
        return _open(*self._kept[name])

    def __iter__(self):
        return iter(self._kept)

    def __len__(self) -> int:
        return len(self._kept)

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _refuse


def fixed(x):
    """逐层换成只读：字典为 Fixed，列表为元组，数组为取自不可写内存的新数组头。"""
    if isinstance(x, Mapping):
        return Fixed({k: fixed(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(fixed(v) for v in x)
    return _open(*_keep(x)) if isinstance(x, np.ndarray) else x


def _keep(x: np.ndarray) -> tuple[bytes, str, tuple[int, ...]]:
    """已经恰为某段不可写字节全部内容的，沿用那段字节，不再复制。"""
    root = x
    while isinstance(root, np.ndarray):
        root = root.base
    whole = isinstance(root, bytes) and x.flags.c_contiguous and x.nbytes == len(root)
    return root if whole else x.tobytes(), x.dtype.str, x.shape


def _open(data: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(data, dtype).reshape(shape) if data else np.empty(shape, dtype)
