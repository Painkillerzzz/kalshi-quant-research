"""本进程禁用外网。用解释器的审计事件拦截，第三方库也绕不过 Python 的 socket；本机进程间通信不受影响。"""

import sys
from collections.abc import Callable

LLM_SDKS = ("anthropic", "openai", "google.genai", "google.generativeai", "mistralai", "cohere", "litellm", "langchain")


def forbid_network() -> Callable[[], int]:
    """返回读取被拦截次数的函数。启用后不能撤销。"""
    seen = []

    def hook(event: str, args: tuple) -> None:
        internet = event in ("socket.connect", "socket.sendto") and isinstance(args[1], tuple)
        if internet or event in ("socket.getaddrinfo", "socket.gethostbyname"):
            seen.append(event)
            raise PermissionError(f"离线运行不得联网: {event}")

    sys.addaudithook(hook)
    return lambda: len(seen)


def loaded_llm_sdks() -> list[str]:
    return [m for m in LLM_SDKS if m in sys.modules]
