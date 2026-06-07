"""JSON 提取和计划校验工具函数。

JSON 容错提取参照 LightRAG 的三层递进策略：
  1. 预处理（去思维链标签 + 去 markdown 围栏）
  2. json_repair 容错解析
  3. 贪婪正则从散文中提取 {…} 再解析
"""
from __future__ import annotations

import re
from typing import Any

import json_repair

# 合法的意图值
VALID_INTENTS = {"analyze_and_approve", "analyze_only"}

# 合法的工具名
VALID_TOOLS = {
    "erp.get_inventory",
    "bi.get_sales",
    "knowledge.search",
    "supplier.get_risk",
    "oa.create_approval_draft",
}

# 每个工具需要的权限
TOOL_PERMISSIONS: dict[str, str] = {
    "erp.get_inventory": "erp:read",
    "bi.get_sales": "bi:read",
    "knowledge.search": "knowledge:read",
    "supplier.get_risk": "supplier:read",
    "oa.create_approval_draft": "oa:approval:write",
}

# ---------------------------------------------------------------------------
# 预处理工具
# ---------------------------------------------------------------------------

# 思维链标签：<think ...> ... </think＞ 或某些模型的 Invocation...Return 格式
_THINK_TAG_PATTERN = re.compile(r"<think[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)

# Markdown 代码块围栏：```json ... ``` 或 ``` ... ```
_CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL
)


def _remove_think_tags(text: str) -> str:
    """去掉 LLM 思维链标签。

    推理模型（如 DeepSeek-R1）会在 JSON 前输出 <think...分析过程...</think＞，
    必须先剥离否则 JSON 解析必败。
    """
    return _THINK_TAG_PATTERN.sub("", text).strip()


def _strip_code_fence(text: str) -> str:
    """去掉 markdown 代码块围栏。

    LLM 训练数据中 JSON 和代码块强关联，即使 prompt 明确要求纯 JSON，
    模型仍经常包裹 ```json ... ```。
    """
    match = _CODE_FENCE_PATTERN.match(text)
    return match.group(1) if match else text


# ---------------------------------------------------------------------------
# 三层容错 JSON 提取（参照 LightRAG pipeline.py _json_extract）
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict[str, Any] | None:
    """从 LLM 响应中提取 JSON 对象。

    三层递进策略：
    1. 预处理（去思维链 + 去围栏）后交给 json_repair 容错解析
    2. 如果失败，用贪婪正则从散文中提取 {…} 再交给 json_repair
    3. 都失败则返回 None

    json_repair 能自动处理：尾随逗号、未引号 key、单引号、注释、
    截断的 JSON 等几十种 LLM 输出畸形问题。
    """
    if not text:
        return None

    # -- 预处理 --
    candidate = text.strip()
    candidate = _remove_think_tags(candidate)
    candidate = _strip_code_fence(candidate)

    # -- 第一层：直接交给 json_repair --
    try:
        obj = json_repair.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # -- 第二层：贪婪正则从散文中提取 {…} --
    m = re.search(r"\{[\s\S]*\}", candidate)
    if m:
        try:
            obj = json_repair.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # -- 第三层：全部失败 --
    return None


def validate_plan(
    data: dict[str, Any],
    permissions: list[str],
    available_tools: set[str] | None = None,
) -> tuple[bool, str]:
    """校验 LLM 生成的计划。

    Args:
        data: 解析后的 JSON
        permissions: 用户权限列表
        available_tools: 可用工具集合（None 时使用默认 VALID_TOOLS）

    Returns:
        (是否合法, 错误信息)
    """
    tools = available_tools or VALID_TOOLS

    # 1. sku 字段（允许 null -- 用户可能只查规则、用商品名代替编号、或不提 SKU）
    sku = data.get("sku")
    if sku is not None and not (isinstance(sku, str) and sku.strip()):
        return False, "sku 字段如果提供必须是非空字符串，否则设为 null。"

    # 2. intent 字段
    intent = data.get("intent")
    if intent not in VALID_INTENTS:
        return False, f"intent 值 '{intent}' 不合法，必须是 {VALID_INTENTS} 之一。"

    # 3. steps 字段
    steps = data.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        return False, "steps 必须是非空数组。"

    # 4. 逐个检查 step
    step_ids = set()
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            return False, f"steps[{i}] 不是对象。"

        sid = step.get("id")
        if not sid:
            return False, f"steps[{i}] 缺少 id 字段。"
        step_ids.add(sid)

        tool = step.get("tool")
        if not tool:
            return False, f"steps[{i}] 缺少 tool 字段。"
        if tool not in tools:
            return False, f"steps[{i}] 的 tool '{tool}' 不是已知工具。可用: {tools}"

        # 工具级权限检查
        required_perm = TOOL_PERMISSIONS.get(tool)
        if required_perm and required_perm not in permissions:
            return False, f"用户没有 {required_perm} 权限，不能使用 {tool}。"

        depends_on = step.get("depends_on", [])
        if not isinstance(depends_on, list):
            return False, f"steps[{i}] 的 depends_on 必须是数组。"
        for dep in depends_on:
            if dep not in [s.get("id") for s in steps]:
                return False, f"steps[{i}] 的 depends_on 引用了不存在的步骤 '{dep}'。"

        # input_template 是可选字段；如果存在，必须是 dict
        input_template = step.get("input_template")
        if input_template is not None and not isinstance(input_template, dict):
            return False, f"steps[{i}] 的 input_template 必须是对象。"

    # 5. OA 步骤规则
    has_oa_write = "oa:approval:write" in permissions
    oa_steps = [s for s in steps if s.get("tool") == "oa.create_approval_draft"]

    if intent == "analyze_only" and oa_steps:
        return False, "intent 是 analyze_only 但包含了 oa 步骤，请去掉 oa 步骤。"

    if not has_oa_write and oa_steps:
        return False, "用户没有 oa:approval:write 权限但包含了 oa 步骤，请去掉 oa 步骤。"

    return True, ""


def validate_plan_all_errors(
    data: dict[str, Any],
    permissions: list[str],
    available_tools: set[str] | None = None,
) -> list[str]:
    """收集计划中的所有校验错误，不提前返回。

    Returns:
        错误列表，空列表表示合法。
    """
    tools = available_tools or VALID_TOOLS
    errors: list[str] = []

    sku = data.get("sku")
    if sku is not None and not (isinstance(sku, str) and sku.strip()):
        errors.append("sku 字段如果提供必须是非空字符串，否则设为 null。")

    intent = data.get("intent")
    if intent not in VALID_INTENTS:
        errors.append(f"intent 值 '{intent}' 不合法，必须是 {VALID_INTENTS} 之一。")

    steps = data.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        errors.append("steps 必须是非空数组。")
        return errors  # steps 无效时后续检查没意义

    step_ids = set()
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            errors.append(f"steps[{i}] 不是对象。")
            continue
        sid = step.get("id")
        if not sid:
            errors.append(f"steps[{i}] 缺少 id 字段。")
            continue
        step_ids.add(sid)

        tool = step.get("tool")
        if not tool:
            errors.append(f"steps[{i}] 缺少 tool 字段。")
            continue
        if tool not in tools:
            errors.append(f"steps[{i}] 的 tool '{tool}' 不是已知工具。")
            continue

        required_perm = TOOL_PERMISSIONS.get(tool)
        if required_perm and required_perm not in permissions:
            errors.append(f"用户没有 {required_perm} 权限，不能使用 {tool}。")

        depends_on = step.get("depends_on", [])
        if not isinstance(depends_on, list):
            errors.append(f"steps[{i}] 的 depends_on 必须是数组。")
        else:
            for dep in depends_on:
                if dep not in [s.get("id") for s in steps]:
                    errors.append(f"steps[{i}] 的 depends_on 引用了不存在的步骤 '{dep}'。")

        input_template = step.get("input_template")
        if input_template is not None and not isinstance(input_template, dict):
            errors.append(f"steps[{i}] 的 input_template 必须是对象。")

    has_oa_write = "oa:approval:write" in permissions
    oa_steps = [s for s in steps if s.get("tool") == "oa.create_approval_draft"]
    if intent == "analyze_only" and oa_steps:
        errors.append("intent 是 analyze_only 但包含了 oa 步骤，请去掉 oa 步骤。")
    if not has_oa_write and oa_steps:
        errors.append("用户没有 oa:approval:write 权限但包含了 oa 步骤，请去掉 oa 步骤。")

    return errors
