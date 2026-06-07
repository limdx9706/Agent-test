"""测试 Executor 的 DAG 推进、参数渲染、脱敏和结果汇总。"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentops_assessment.agent.executor import (
    Executor,
    _render_args,
    _summarize_results,
)
from agentops_assessment.agent.sanitize import sanitize_output as _sanitize_output
from agentops_assessment.agent.planner import PlanStep
from agentops_assessment.agent.state import StepState


# ===========================================================================
# 1. 参数渲染
# ===========================================================================

class TestRenderArgs:
    def test_literal_values(self):
        """字面量直接传递。"""
        template = {"sku": "SKU-001", "top_k": 3}
        result = _render_args(template, {}, {})
        assert result == {"sku": "SKU-001", "top_k": 3}

    def test_context_ref(self):
        """$context.xxx 从上下文取值。"""
        template = {"user_permissions": "$context.permissions"}
        ctx = {"permissions": ["erp:read", "bi:read"]}
        result = _render_args(template, ctx, {})
        assert result == {"user_permissions": ["erp:read", "bi:read"]}

    def test_dep_output_ref(self):
        """$step_N.field 从上游步骤输出取值。"""
        template = {"supplier_id": "$step_1.supplier_id"}
        dep_outputs = {"step_1": {"supplier_id": "SUP-ACME", "sku": "SKU-001"}}
        result = _render_args(template, {}, dep_outputs)
        assert result == {"supplier_id": "SUP-ACME"}

    def test_mixed(self):
        """混合使用三种值。"""
        template = {
            "query": "库存异常处理规则",
            "user_permissions": "$context.permissions",
            "top_k": 3,
        }
        ctx = {"permissions": ["knowledge:read"]}
        result = _render_args(template, ctx, {})
        assert result == {
            "query": "库存异常处理规则",
            "user_permissions": ["knowledge:read"],
            "top_k": 3,
        }

    def test_missing_context_returns_none(self):
        """$context.xxx 不存在时返回 None。"""
        template = {"foo": "$context.bar"}
        result = _render_args(template, {}, {})
        assert result == {"foo": None}


# ===========================================================================
# 2. 敏感字段脱敏
# ===========================================================================

class TestSanitizeOutput:
    def test_removes_sensitive_keys(self):
        """删除 vendor_secret 和 unit_cost_usd。"""
        output = {
            "sku": "SKU-001",
            "warehouse": "WH-SH-01",
            "stock_gap": 32,
            "vendor_secret": "ACME-TIER-2-REBATE",
            "unit_cost_usd": 72.5,
        }
        result = _sanitize_output(output)
        assert "vendor_secret" not in result
        assert "unit_cost_usd" not in result
        assert result["sku"] == "SKU-001"
        assert result["stock_gap"] == 32

    def test_no_sensitive_keys(self):
        """不含敏感字段时不改动。"""
        output = {"sku": "SKU-001", "risk_level": "medium"}
        assert _sanitize_output(output) == output


# ===========================================================================
# 3. 结果汇总
# ===========================================================================

class TestSummarizeResults:
    def test_full_result(self):
        """5 步全部成功时 result 包含所有必需字段。"""
        steps = [
            StepState(
                step_id="step_1", tool_name="erp.get_inventory", status="completed",
                output={"sku": "SKU-001", "warehouse": "WH-SH-01", "stock_gap": 32},
            ),
            StepState(
                step_id="step_2", tool_name="bi.get_sales", status="completed",
                output={"forecast_units_next_14d": 192},
            ),
            StepState(
                step_id="step_3", tool_name="knowledge.search", status="completed",
                output={"citations": [{"doc_id": "d1", "title": "规则1"}]},
            ),
            StepState(
                step_id="step_4", tool_name="supplier.get_risk", status="completed",
                output={"supplier_id": "SUP-ACME", "risk_level": "medium"},
            ),
            StepState(
                step_id="step_5", tool_name="oa.create_approval_draft", status="completed",
                output={"approval_draft_id": "OA-DRAFT-SKU-001-abc12345"},
            ),
        ]
        result = _summarize_results(steps)
        assert result["sku"] == "SKU-001"
        assert result["warehouse"] == "WH-SH-01"
        assert result["stock_gap"] == 32
        assert result["forecast_units_next_14d"] == 192
        assert result["supplier_risk"]["risk_level"] == "medium"
        assert result["citations"] == [{"doc_id": "d1", "title": "规则1"}]
        assert result["approval_draft_id"] == "OA-DRAFT-SKU-001-abc12345"
        assert result["recommended_action"] == "create_replenishment_approval"

    def test_no_oa_step(self):
        """无 OA 步骤时 result 不含 approval_draft_id。"""
        steps = [
            StepState(step_id="s1", tool_name="erp.get_inventory", status="completed",
                      output={"sku": "SKU-001", "warehouse": "WH-SH-01", "stock_gap": 32}),
            StepState(step_id="s2", tool_name="bi.get_sales", status="completed",
                      output={"forecast_units_next_14d": 192}),
            StepState(step_id="s3", tool_name="knowledge.search", status="completed",
                      output={"citations": []}),
            StepState(step_id="s4", tool_name="supplier.get_risk", status="completed",
                      output={"supplier_id": "SUP-ACME", "risk_level": "medium"}),
        ]
        result = _summarize_results(steps)
        assert "approval_draft_id" not in result
        assert "recommended_action" not in result


# ===========================================================================
# 4. Executor 集成测试
# ===========================================================================

# 各工具的 mock 返回值
ERP_OUTPUT = {
    "sku": "SKU-001",
    "name": "Smart barcode scanner",
    "warehouse": "WH-SH-01",
    "current_stock": 18,
    "safety_stock": 50,
    "reserved_stock": 12,
    "supplier_id": "SUP-ACME",
    "stock_gap": 32,
    "vendor_secret": "ACME-TIER-2-REBATE",
    "unit_cost_usd": 72.5,
}

BI_OUTPUT = {
    "sku": "SKU-001",
    "weekly_units": 96,
    "avg_daily_units_14d": 13.7,
    "forecast_units_next_14d": 192,
    "sales_usd_14d": 18432,
    "stockout_risk": "high",
}

SUPPLIER_OUTPUT = {
    "supplier_id": "SUP-ACME",
    "risk_level": "medium",
    "lead_time_days": 9,
    "recent_delay_count": 2,
    "recommended_buffer_days": 5,
}

KNOWLEDGE_OUTPUT = {
    "answer": "库存低于安全库存时触发补货",
    "citations": [{"doc_id": "d1", "title": "补货规则", "source_path": "/rules/replenish.md"}],
}

OA_OUTPUT = {
    "approval_draft_id": "OA-DRAFT-SKU-001-abc12345",
    "status": "draft",
    "approval_type": "inventory_replenishment",
    "required_approver_role": "ops_manager",
}


def _make_tool_mock(return_map: dict[str, dict]) -> MagicMock:
    """创建一个 mock ToolRegistry，根据工具名返回预设值。"""
    registry = MagicMock()
    registry.call = MagicMock(side_effect=lambda name, args: return_map[name])
    return registry


def _make_full_plan(with_oa: bool = True) -> list[PlanStep]:
    """生成标准 5 步计划（或 4 步无 OA）。"""
    steps = [
        PlanStep(id="step_1", tool_name="erp.get_inventory", description="查询库存",
                 input_template={"sku": "SKU-001"}, depends_on=[]),
        PlanStep(id="step_2", tool_name="bi.get_sales", description="查询销售",
                 input_template={"sku": "SKU-001"}, depends_on=[]),
        PlanStep(id="step_3", tool_name="knowledge.search", description="查询知识库",
                 input_template={"query": "库存异常处理规则", "user_permissions": "$context.permissions", "top_k": 3},
                 depends_on=[]),
        PlanStep(id="step_4", tool_name="supplier.get_risk", description="查询供应商风险",
                 input_template={"supplier_id": "$step_1.supplier_id"},
                 depends_on=["step_1"]),
    ]
    if with_oa:
        steps.append(
            PlanStep(id="step_5", tool_name="oa.create_approval_draft", description="创建审批草稿",
                     input_template={"sku": "SKU-001", "approval_type": "inventory_replenishment"},
                     depends_on=["step_1", "step_2", "step_3", "step_4"]),
        )
    return steps


class TestExecutorFullChain:
    def test_full_chain_success(self):
        """5 步全部成功，result 字段完整。"""
        registry = _make_tool_mock({
            "erp.get_inventory": ERP_OUTPUT,
            "bi.get_sales": BI_OUTPUT,
            "supplier.get_risk": SUPPLIER_OUTPUT,
            "knowledge.search": KNOWLEDGE_OUTPUT,
            "oa.create_approval_draft": OA_OUTPUT,
        })
        executor = Executor(registry=registry)
        plan = _make_full_plan(with_oa=True)
        context = {"permissions": ["erp:read", "bi:read", "knowledge:read", "supplier:read", "oa:approval:write"]}

        state = executor.execute("run-1", plan, context)

        assert state.status == "completed"
        assert state.result["sku"] == "SKU-001"
        assert state.result["stock_gap"] == 32
        assert state.result["forecast_units_next_14d"] == 192
        assert state.result["supplier_risk"]["risk_level"] == "medium"
        assert state.result["approval_draft_id"] == "OA-DRAFT-SKU-001-abc12345"
        assert state.result["citations"]

        # 所有步骤 completed
        assert all(s.status == "completed" for s in state.steps)

    def test_erp_fails_supplier_skipped(self):
        """ERP 失败 -> supplier（依赖 erp）被 skipped -> OA（依赖 supplier）也被 skipped。"""
        def mock_call(name, args):
            if name == "erp.get_inventory":
                raise KeyError("ERP 样例数据中不存在 SKU: SKU-999")
            return {"sku": "SKU-999"}

        registry = MagicMock()
        registry.call = MagicMock(side_effect=mock_call)
        executor = Executor(registry=registry)
        plan = _make_full_plan(with_oa=True)
        context = {"permissions": []}

        state = executor.execute("run-2", plan, context)

        # erp failed
        erp_step = next(s for s in state.steps if s.tool_name == "erp.get_inventory")
        assert erp_step.status == "failed"

        # supplier skipped（依赖 erp）
        supplier_step = next(s for s in state.steps if s.tool_name == "supplier.get_risk")
        assert supplier_step.status == "skipped"
        assert "step_1" in supplier_step.error

        # OA skipped（依赖 supplier，supplier 被 skipped）
        oa_step = next(s for s in state.steps if s.tool_name == "oa.create_approval_draft")
        assert oa_step.status == "skipped"

        # bi 和 knowledge 不依赖 erp，应该正常完成
        bi_step = next(s for s in state.steps if s.tool_name == "bi.get_sales")
        assert bi_step.status == "completed"

        assert state.status == "completed"  # 至少有步骤成功

    def test_no_oa_step(self):
        """计划无 OA 步骤时 result 不含 approval_draft_id。"""
        registry = _make_tool_mock({
            "erp.get_inventory": ERP_OUTPUT,
            "bi.get_sales": BI_OUTPUT,
            "supplier.get_risk": SUPPLIER_OUTPUT,
            "knowledge.search": KNOWLEDGE_OUTPUT,
        })
        executor = Executor(registry=registry)
        plan = _make_full_plan(with_oa=False)
        context = {"permissions": []}

        state = executor.execute("run-3", plan, context)

        assert state.status == "completed"
        assert "approval_draft_id" not in state.result
        assert "recommended_action" not in state.result

    def test_sensitive_fields_redacted(self):
        """ERP 输出含 vendor_secret / unit_cost_usd，StepState.output 和 result 中不含。"""
        registry = _make_tool_mock({
            "erp.get_inventory": ERP_OUTPUT,
            "bi.get_sales": BI_OUTPUT,
            "supplier.get_risk": SUPPLIER_OUTPUT,
            "knowledge.search": KNOWLEDGE_OUTPUT,
        })
        executor = Executor(registry=registry)
        plan = _make_full_plan(with_oa=False)
        context = {"permissions": []}

        state = executor.execute("run-4", plan, context)

        erp_step = next(s for s in state.steps if s.tool_name == "erp.get_inventory")
        assert "vendor_secret" not in erp_step.output
        assert "unit_cost_usd" not in erp_step.output

        # result 也不含（通过汇总函数）
        import json
        result_text = json.dumps(state.result, ensure_ascii=False)
        assert "vendor_secret" not in result_text
        assert "unit_cost_usd" not in result_text

    def test_supplier_uses_erp_output(self):
        """supplier.get_risk 的 supplier_id 从 erp 输出中获取。"""
        calls = []

        def mock_call(name, args):
            calls.append((name, args))
            if name == "erp.get_inventory":
                return ERP_OUTPUT
            if name == "supplier.get_risk":
                return SUPPLIER_OUTPUT
            return {}

        registry = MagicMock()
        registry.call = MagicMock(side_effect=mock_call)
        executor = Executor(registry=registry)
        plan = _make_full_plan(with_oa=False)
        context = {"permissions": []}

        executor.execute("run-5", plan, context)

        # 验证 supplier.get_risk 收到的 supplier_id 来自 erp 输出
        supplier_call = next(c for c in calls if c[0] == "supplier.get_risk")
        assert supplier_call[1]["supplier_id"] == "SUP-ACME"
