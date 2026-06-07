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
        timeout: int = 120,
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

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """调用 LLM 并返回统一格式的结果。

        Args:
            prompt: 用户消息内容
            system_prompt: 可选的系统提示词，用于约束 LLM 的输出格式和行为
            tools: OpenAI function calling 格式的工具列表。传入时使用
                     tool_choice="required" 强制 LLM 调用工具。
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "required"

        start = time.time()
        response = self.client.chat.completions.create(**kwargs)
        elapsed = time.time() - start

        choice = response.choices[0]
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        # 如果 LLM 返回了 tool_calls，提取第一个的参数作为 JSON
        tool_calls = choice.message.tool_calls
        if tool_calls:
            import json
            raw_args = tool_calls[0].function.arguments
            text = json.loads(raw_args) if raw_args else ""
        else:
            text = choice.message.content or ""

        return {
            "text": text if isinstance(text, str) else json.dumps(text, ensure_ascii=False),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "model": self.model,
            "elapsed_seconds": round(elapsed, 2),
        }

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0,
    ) -> dict[str, Any]:
        """多轮对话接口，供 SmartExecutor 逐步调用。

        与 complete() 的区别：
        - complete() 接受单条 prompt，内部构造 messages，tool_choice=required
        - chat() 接受完整 messages 列表，调用者管理对话历史
        - chat() 返回原始 tool_calls 结构，不自动解析为 text
        - tool_choice="auto"，LLM 可以选择不调工具

        Returns:
            {
                "content": str | None,
                "tool_calls": [{"id", "function": {"name", "arguments"}}] | None,
                "prompt_tokens": int,
                "completion_tokens": int,
            }
        """
        import json as _json

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        start = time.time()
        response = self.client.chat.completions.create(**kwargs)
        elapsed = time.time() - start

        choice = response.choices[0]
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        # 提取原始 tool_calls 结构
        raw_tool_calls = choice.message.tool_calls
        tool_calls = None
        if raw_tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in raw_tool_calls
            ]

        return {
            "content": choice.message.content,
            "tool_calls": tool_calls,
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
