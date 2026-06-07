"""Planner 的 LLM Prompt 模板。

Planner 负责决定"调哪些工具、什么顺序、什么依赖"，
并为每个步骤生成 input_template（工具调用参数）。
"""
from __future__ import annotations

import json
from typing import Any

from agentops_assessment.agent.tools import ToolRegistry


def build_tool_schemas_section(registry: ToolRegistry) -> str:
    """从 ToolRegistry 的元数据生成工具参数、返回值、示例描述，注入提示词。"""
    lines = ["## 工具参数与返回值详情", ""]
    for tool in registry.get_tool_schemas():
        lines.append(f"### {tool['name']}")
        lines.append(f"- 描述: {tool['description']}")
        params_desc = ", ".join(
            f"`{k}` ({v})" for k, v in tool["params"].items()
        )
        lines.append(f"- 参数: {params_desc}")
        lines.append(f"- 返回字段: {', '.join(tool['returns'])}")
        if tool.get("example"):
            lines.append(f"- input_template 示例: {json.dumps(tool['example'], ensure_ascii=False)}")
        lines.append("")
    return "\n".join(lines)


PLANNER_SYSTEM_PROMPT = """你是一个企业库存分析系统的任务规划器。

根据用户的自然语言指令，结合可用工具的能力和参数，规划出最合适的工具调用步骤。
只输出用户实际需要的步骤，不要添加多余的步骤，也不要遗漏用户需要的步骤。

## 硬约束（不可违反）

- 用户只能使用其权限范围内的工具，无权限的工具禁止调用。
- 需要 SKU 参数的工具（erp、bi、oa），只有在用户指令中能识别出 SKU 时才能调用。
- supplier.get_risk 依赖 erp.get_inventory 的返回（supplier_id），必须声明依赖。
- erp、bi、knowledge 三者之间无依赖，可并行。
- oa.create_approval_draft 需要库存、销售、供应商等信息作为输入依据，有明确的依赖。
- 每个步骤的 input_template 只允许使用工具描述中列出的参数，不要编造不存在的参数名。

## input_template 占位符

- 字面量：直接填入实际值（如 "SKU-001"、3）
- $step_X.field：引用上游步骤输出中的字段（如 "$step_1.supplier_id"）
- $context.xxx：引用调用上下文中的字段

## 输出要求

提取 sku（无则 null）和 intent（analyze_and_approve / analyze_only），然后规划步骤。
knowledge.search 的 query 应根据用户指令生成有针对性的搜索词，不要写死。
"""

# ---------------------------------------------------------------------------
# OA 意图判定器提示词
# ---------------------------------------------------------------------------
OA_JUDGE_SYSTEM = (
    "你是一个意图判定器，判断用户请求是否需要创建审批草稿（OA审批）。\n\n"
    "需要审批：用户明确要求生成审批、发起审批、走审批流程、补货审批、或生成审批建议。\n"
    "不需要审批：用户只要求查看、分析、查询、了解数据，或明确说不要审批/不需要/OA/只分析。\n"
    "只调用 judge_oa_intent 工具输出布尔值。"
)


def build_planner_prompt(
    prompt: str,
    context: dict,
    tool_names: list[str],
    error_feedback: str = "",
    registry: ToolRegistry | None = None,
) -> str:
    """构造给 LLM 的完整 prompt。"""
    permissions = context.get("permissions", [])
    has_oa_write = "oa:approval:write" in permissions

    parts = [
        f"用户指令: {prompt}",
        f"用户权限: {', '.join(permissions) if permissions else '无'}",
        f"可用工具: {', '.join(tool_names)}",
        f"是否可创建审批: {'是' if has_oa_write else '否'}",
    ]

    if registry:
        parts.append("")
        parts.append(build_tool_schemas_section(registry))

    if error_feedback:
        parts.append("")
        parts.append(f"上一轮计划校验失败:\n{error_feedback}")
        parts.append("请根据错误信息修正计划，重新提交。")

    return "\n".join(parts)
