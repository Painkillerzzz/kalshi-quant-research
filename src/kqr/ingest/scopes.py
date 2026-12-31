"""录制密钥的权限判定。允许清单：集合必须恰为 {read}。"""


class ScopeRefused(RuntimeError):
    pass


def require_read_only(payload, own_key_id: str) -> None:
    """payload 为 GET /api_keys 的响应。任何不完整之处都视为没有证明。异常不含密钥标识。"""
    rows = payload.get("api_keys") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ScopeRefused("权限接口返回不完整")
    mine = [r for r in rows if isinstance(r, dict) and r.get("api_key_id") == own_key_id]
    if len(mine) != 1:
        raise ScopeRefused("找不到自身密钥")
    scopes = mine[0].get("scopes")
    if not isinstance(scopes, list) or not all(isinstance(s, str) for s in scopes):
        raise ScopeRefused("权限列表不完整")
    if set(scopes) != {"read"}:
        raise ScopeRefused("密钥权限必须恰为 read，请重建最小权限密钥")
