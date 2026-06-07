"""测试 LLM 切换机制：FakeLLM / RealLLM / 工厂函数 / Protocol 兼容性。"""
from __future__ import annotations

import os
from unittest.mock import patch

import pytest


# ===========================================================================
# 1. FakeLLM 仍然正常工作
# ===========================================================================
class TestFakeLLM:
    def test_returns_dict_with_required_fields(self):
        from agentops_assessment.agent.fake_llm import FakeLLM

        llm = FakeLLM()
        result = llm.complete("hello")

        assert "text" in result
        assert "prompt_tokens" in result
        assert "completion_tokens" in result
        assert isinstance(result["text"], str)
        assert result["prompt_tokens"] >= 1

    def test_deterministic_output(self):
        from agentops_assessment.agent.fake_llm import FakeLLM

        llm = FakeLLM()
        r1 = llm.complete("same prompt")
        r2 = llm.complete("same prompt")
        assert r1["text"] == r2["text"]

    def test_different_prompts_give_different_outputs(self):
        from agentops_assessment.agent.fake_llm import FakeLLM

        llm = FakeLLM()
        r1 = llm.complete("prompt A")
        r2 = llm.complete("prompt B")
        assert r1["text"] != r2["text"]


# ===========================================================================
# 2. Protocol 兼容性 -- FakeLLM 和 RealLLM 都满足 LLMProtocol
# ===========================================================================
class TestProtocolConformance:
    def test_fake_llm_satisfies_protocol(self):
        from agentops_assessment.agent.fake_llm import FakeLLM
        from agentops_assessment.agent.real_llm import LLMProtocol

        llm = FakeLLM()
        assert isinstance(llm, LLMProtocol)

    def test_real_llm_satisfies_protocol(self):
        """RealLLM 需要配置才能实例化，所以只做结构检查。"""
        from agentops_assessment.agent.real_llm import LLMProtocol, RealLLM

        # 检查 RealLLM 有 complete 方法
        assert hasattr(RealLLM, "complete")
        # Protocol 是 runtime_checkable 的，检查类结构
        # 注意：RealLLM 没有配置时不能实例化，这里只验证方法签名存在


# ===========================================================================
# 3. 工厂函数 -- 根据 provider 创建正确的实例
# ===========================================================================
class TestCreateLLM:
    def test_default_is_fake(self):
        from agentops_assessment.agent.real_llm import create_llm

        with patch.dict(os.environ, {}, clear=True):
            # 没有 LLM_PROVIDER 环境变量，默认 fake
            os.environ.pop("LLM_PROVIDER", None)
            llm = create_llm()
            assert llm.__class__.__name__ == "FakeLLM"

    def test_explicit_fake(self):
        from agentops_assessment.agent.real_llm import create_llm

        llm = create_llm(provider="fake")
        assert llm.__class__.__name__ == "FakeLLM"

    def test_explicit_real_without_config_raises(self, monkeypatch):
        from agentops_assessment.agent.real_llm import create_llm

        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("LLM_BASE_URL", raising=False)

        with pytest.raises(ValueError, match="LLM_API_KEY"):
            create_llm(provider="real", base_url="", api_key="")

    def test_explicit_real_with_config(self):
        from agentops_assessment.agent.real_llm import create_llm

        llm = create_llm(
            provider="real",
            base_url="https://fake-url.example.com/v1",
            api_key="test-key",
            model="test-model",
        )
        assert llm.__class__.__name__ == "RealLLM"
        assert llm.model == "test-model"

    def test_unknown_provider_raises(self):
        from agentops_assessment.agent.real_llm import create_llm

        with pytest.raises(ValueError, match="未知的 LLM provider"):
            create_llm(provider="gemini")


# ===========================================================================
# 4. Planner 能接受两种 LLM
# ===========================================================================
class TestPlannerLLMInjection:
    def test_planner_with_default_llm(self):
        """默认应该用 FakeLLM（因为没有配置 LLM_PROVIDER）。"""
        from agentops_assessment.agent.planner import Planner

        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("LLM_PROVIDER", None)
            planner = Planner()
            assert planner.llm.__class__.__name__ == "FakeLLM"

    def test_planner_with_explicit_fake(self):
        from agentops_assessment.agent.fake_llm import FakeLLM
        from agentops_assessment.agent.planner import Planner

        fake = FakeLLM()
        planner = Planner(llm=fake)
        assert planner.llm is fake

    def test_planner_with_explicit_real(self):
        from agentops_assessment.agent.planner import Planner
        from agentops_assessment.agent.real_llm import RealLLM

        real = RealLLM(
            base_url="https://fake-url.example.com/v1",
            api_key="test-key",
            model="test-model",
        )
        planner = Planner(llm=real)
        assert planner.llm is real
        assert planner.llm.__class__.__name__ == "RealLLM"

    def test_planner_create_plan_still_returns_placeholder(self):
        """确认无 LLM 时 Planner 仍能生成基于规则的计划。"""
        from agentops_assessment.agent.planner import Planner

        planner = Planner()
        plan = planner.create_plan("分析 SKU-001 库存异常")
        assert len(plan) >= 1
        # 无 LLM 时走基于规则的 fallback，返回真实工具步骤
        assert plan[0].tool_name in {
            "erp.get_inventory", "bi.get_sales", "supplier.get_risk",
            "knowledge.search", "oa.create_approval_draft",
        }


# ===========================================================================
# 5. RealLLM 真实调用（需要网络 + API 配置，标记为集成测试）
# ===========================================================================
@pytest.mark.skipif(
    not os.getenv("LLM_API_KEY"),
    reason="需要配置 LLM_API_KEY 环境变量才能运行集成测试",
)
class TestRealLLMIntegration:
    def test_real_llm_returns_valid_response(self):
        """真实调用 API，验证返回格式。"""
        from agentops_assessment.agent.real_llm import RealLLM

        llm = RealLLM(
            base_url=os.getenv("LLM_BASE_URL"),
            api_key=os.getenv("LLM_API_KEY"),
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
        )
        result = llm.complete("请用一句话回答：1+1等于几？")

        assert isinstance(result["text"], str)
        assert len(result["text"]) > 0
        assert result["prompt_tokens"] > 0
        assert result["completion_tokens"] > 0
        print(f"\n[RealLLM 响应] {result['text']}")
        print(f"[Token 用量] prompt={result['prompt_tokens']}, completion={result['completion_tokens']}")
        print(f"[耗时] {result['elapsed_seconds']}s, 模型={result['model']}")
