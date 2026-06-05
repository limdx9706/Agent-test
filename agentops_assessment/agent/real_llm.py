"""LLM 统一接口与真实实现。

参照 hello-agents 的 HelloAgentsLLM 和 openOii 的 TextService，
定义 Protocol 接口，让 FakeLLM 和 RealLLM 可以无缝切换。
"""
from __future__ import annotations

import os
import time
from typing import Any, Protocol, runtime_checkable

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Protocol 接口 -- 所有 LLM 实现必须满足
# ---------------------------------------------------------------------------
@runtime_checkable
class LLMProtocol(Protocol):
    """LLM 统一接口。只要实现了 complete() 方法，就是合法的 LLM。"""

    def complete(self, prompt: str) -> dict[str, Any]:
        """调用 LLM 生成响应。

        Returns:
            {"text": str, "prompt_tokens": int, "completion_tokens": int}
        """
        ...


# ---------------------------------------------------------------------------
# RealLLM -- 用 OpenAI SDK 调兼容 API（智谱 / DeepSeek / MiMo 等）
# ---------------------------------------------------------------------------
class RealLLM:
    """基于 OpenAI 兼容 API 的真实 LLM 实现。

    配置来源（优先级从高到低）：
    1. 构造函数传入的参数
    2. 环境变量 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
    3. .env 文件
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int = 60,
    ) -> None:
        # 延迟导入，没装 openai 包时不会在 import 阶段报错
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "使用 RealLLM 需要安装 openai 包: pip install openai"
            ) from exc

        self.base_url = base_url or os.getenv("LLM_BASE_URL", "")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", "deepseek-chat")
        self.timeout = timeout

        if not self.api_key:
            raise ValueError(
                "LLM_API_KEY 未配置。请设置环境变量或传入 api_key 参数。"
            )
        if not self.base_url:
            raise ValueError(
                "LLM_BASE_URL 未配置。请设置环境变量或传入 base_url 参数。"
            )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    def complete(self, prompt: str) -> dict[str, Any]:
        """调用 LLM 并返回统一格式的结果。"""
        messages = [{"role": "user", "content": prompt}]

        start = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
        )
        elapsed = time.time() - start

        choice = response.choices[0]
        text = choice.message.content or ""

        # 兼容不同 API 返回的 usage 字段
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "model": self.model,
            "elapsed_seconds": round(elapsed, 2),
        }


# ---------------------------------------------------------------------------
# 工厂函数 -- 根据环境变量自动选择 LLM 实现
# ---------------------------------------------------------------------------
def create_llm(provider: str | None = None, **kwargs) -> LLMProtocol:
    """根据 provider 创建 LLM 实例。

    Args:
        provider: "fake" 或 "real"。为 None 时读取环境变量 LLM_PROVIDER，
                  默认使用 "fake"。
        **kwargs: 传给 RealLLM 的额外参数（base_url, api_key, model 等）。
    """
    # 延迟导入 FakeLLM，避免循环引用
    from agentops_assessment.agent.fake_llm import FakeLLM

    if provider is None:
        provider = os.getenv("LLM_PROVIDER", "fake")

    if provider == "fake":
        return FakeLLM()
    elif provider == "real":
        return RealLLM(**kwargs)
    else:
        raise ValueError(f"未知的 LLM provider: {provider}，支持 'fake' 或 'real'")
