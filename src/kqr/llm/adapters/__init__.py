"""三家供应商的请求构造与响应解释。全是纯函数，不导入供应商软件包，不联网，不接触凭据。"""

from kqr.llm.adapters import anthropic, google, openai

ADAPTERS = {"anthropic": anthropic, "openai": openai, "google": google}
