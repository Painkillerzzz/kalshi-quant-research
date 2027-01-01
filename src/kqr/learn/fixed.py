"""只读容器与数组：留存的模型与结果交给多方读取，任何一方都改不动。

防的是无意改动，不防刻意调用 dict.__setitem__ 之类的底层方法。深拷贝与序列化后容器仍只读，数组则是独立的可写副本。
"""

from collections.abc import Mapping

import numpy as np


class Fixed(dict):
    """只读字典，可照常比较、序列化与深拷贝。"""

    def _refuse(self, *_, **__):
        raise TypeError("这份内容只读，请另建副本再改")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self):
        return Fixed, (dict(self),)


def fixed(x):
    """逐层换成只读：字典为 Fixed，列表为元组，数组取自不可写的内存。已经只读的数组不再复制。"""
    if isinstance(x, Mapping):
        return Fixed({k: fixed(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(fixed(v) for v in x)
    return _array(x) if isinstance(x, np.ndarray) else x


def _array(x: np.ndarray) -> np.ndarray:
    root = x
    while isinstance(root, np.ndarray):
        root = root.base
    if isinstance(root, bytes) or not x.size:
        return x
    return np.frombuffer(x.tobytes(), x.dtype).reshape(x.shape)
