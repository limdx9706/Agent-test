"""测试 Planner 的计划生成和 ReAct 校验循环。"""
from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from agentops_assessment.agent.planner import Planner, PlanStep
from agentops_assessment.agent.fake_llm import FakeLLM


# ===========================================================================
# 1. PlanStep 数据结构
# ===========================================================================
class TestPlanStep:
    def test_has_depends_on_field(self):
        step = PlanStep(
            id="step_1", tool_name="erp.get_inventory",
            description="test", depends_on=["step_0"],
        )
        assert step.depends_on == ["step_0"]

    def test_default_depends_on_is_empty(self):
        step = PlanStep(id="s", tool_name="t", description="d")
        assert step.depends_on == []


# ===========================================================================
# 2. Fallback 计划（FakeLLM 不生成有效 JSON，Planner 走 fallback）
# ===========================================================================
class TestPlannerFallback:
    def test_fallback_extracts_sku(self):
        """FakeLLM 不生成合法 JSON，fallback 用正则提取 SKU。"""
        planner = Planner(llm=FakeLLM())
        plan = planner.create_plan("分析 SKU-001 库存异常", context={"permissions": []})
        assert len(plan) >= 4
        assert plan[0].tool_name == "erp.get_inventory"

    def test_fallback_supplier_depends_on_erp(self):
        """fallback 计划中 supplier 步骤依赖 erp 步骤。"""
        planner = Planner(llm=FakeLLM())
        plan = planner.create_plan("分析 SKU-002", context={"permissions": []})
        supplier_step = next(s for s in plan if s.tool_name == "supplier.get_risk")
        assert "step_1" in supplier_step.depends_on

    def test_fallback_no_oa_without_permission(self):
        """无 oa:approval:write 权限时 fallback 不含 OA 步骤。"""
        planner = Planner(llm=FakeLLM())
        plan = planner.create_plan(
            "分析 SKU-001", context={"permissions": ["erp:read"]}
        )
        oa_steps = [s for s in plan if s.tool_name == "oa.create_approval_draft"]
        assert len(oa_steps) == 0

    def test_fallback_has_oa_with_permission(self):
        """有 oa:approval:write 权限时 fallback 包含 OA 步骤。"""
        planner = Planner(llm=FakeLLM())
        plan = planner.create_plan(
            "分析 SKU-001",
            context={"permissions": ["oa:approval:write", "erp:read"]},
        )
        oa_steps = [s for s in plan if s.tool_name == "oa.create_approval_draft"]
        assert len(oa_steps) == 1
        # OA 步骤依赖前面所有步骤
        assert len(oa_steps[0].depends_on) >= 4

    def test_fallback_unknown_sku(self):
        """prompt 中没有 SKU 时只能用 knowledge.search。"""
        planner = Planner(llm=FakeLLM())
        plan = planner.create_plan("帮我分析库存", context={"permissions": []})
        assert plan[0].tool_name == "knowledge.search"
        assert len(plan) == 1


# ===========================================================================
# 3. JSON 提取工具函数
# ===========================================================================
class TestExtractJson:
    def test_plain_json(self):
        from agentops_assessment.agent.parse_utils import extract_json
        result = extract_json('{"sku": "SKU-001", "intent": "analyze_only"}')
        assert result == {"sku": "SKU-001", "intent": "analyze_only"}

    def test_json_in_markdown_block(self):
        from agentops_assessment.agent.parse_utils import extract_json
        result = extract_json('```json\n{"sku": "SKU-001"}\n```')
        assert result == {"sku": "SKU-001"}

    def test_json_with_surrounding_text(self):
        from agentops_assessment.agent.parse_utils import extract_json
        result = extract_json('好的，这是计划：\n{"sku": "SKU-001"}\n请查看。')
        assert result == {"sku": "SKU-001"}

    def test_invalid_text_returns_none(self):
        from agentops_assessment.agent.parse_utils import extract_json
        result = extract_json("这不是 JSON")
        assert result is None

    def test_trailing_comma_fixed(self):
        from agentops_assessment.agent.parse_utils import extract_json
        result = extract_json('{"steps": [1, 2,]}')
        assert result == {"steps": [1, 2]}


# ===========================================================================
# 4. 计划校验
# ===========================================================================
class TestValidatePlan:
    def test_valid_full_plan(self):
        from agentops_assessment.agent.parse_utils import validate_plan
        data = {
            "sku": "SKU-001",
            "intent": "analyze_and_approve",
            "steps": [
                {"id": "s1", "tool": "erp.get_inventory", "depends_on": []},
                {"id": "s2", "tool": "bi.get_sales", "depends_on": []},
                {"id": "s3", "tool": "knowledge.search", "depends_on": []},
                {"id": "s4", "tool": "supplier.get_risk", "depends_on": ["s1"]},
                {"id": "s5", "tool": "oa.create_approval_draft",
                 "depends_on": ["s1", "s2", "s3", "s4"]},
            ],
        }
        perms = ["erp:read", "bi:read", "knowledge:read", "supplier:read", "oa:approval:write"]
        valid, error = validate_plan(data, perms)
        assert valid, f"Expected valid, got: {error}"

    def test_missing_sku(self):
        from agentops_assessment.agent.parse_utils import validate_plan
        valid, error = validate_plan({"sku": "", "intent": "analyze_only", "steps": []}, [])
        assert not valid
        assert "sku" in error

    def test_invalid_intent(self):
        from agentops_assessment.agent.parse_utils import validate_plan
        valid, error = validate_plan({"sku": "X", "intent": "delete_all", "steps": []}, [])
        assert not valid
        assert "intent" in error

    def test_analyze_only_with_oa_step(self):
        """intent 是 analyze_only 但包含 OA 步骤 -> 不合法。"""
        from agentops_assessment.agent.parse_utils import validate_plan
        data = {
            "sku": "SKU-001", "intent": "analyze_only",
            "steps": [{"id": "s1", "tool": "oa.create_approval_draft", "depends_on": []}],
        }
        valid, error = validate_plan(data, ["oa:approval:write"])
        assert not valid
        assert "analyze_only" in error

    def test_no_oa_permission_with_oa_step(self):
        """无 oa 权限但包含 OA 步骤 -> 不合法。"""
        from agentops_assessment.agent.parse_utils import validate_plan
        data = {
            "sku": "SKU-001", "intent": "analyze_and_approve",
            "steps": [{"id": "s1", "tool": "oa.create_approval_draft", "depends_on": []}],
        }
        valid, error = validate_plan(data, ["erp:read"])
        assert not valid
        assert "权限" in error

    def test_unknown_tool(self):
        from agentops_assessment.agent.parse_utils import validate_plan
        data = {
            "sku": "SKU-001", "intent": "analyze_only",
            "steps": [{"id": "s1", "tool": "hack.the_mainframe", "depends_on": []}],
        }
        valid, error = validate_plan(data, [])
        assert not valid
        assert "tool" in error

    def test_dangling_depends_on(self):
        """depends_on 引用不存在的步骤 -> 不合法。"""
        from agentops_assessment.agent.parse_utils import validate_plan
        data = {
            "sku": "SKU-001", "intent": "analyze_only",
            "steps": [{"id": "s1", "tool": "erp.get_inventory", "depends_on": ["s99"]}],
        }
        valid, error = validate_plan(data, ["erp:read"])
        assert not valid
        assert "不存在" in error
