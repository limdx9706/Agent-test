from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agentops_assessment.agent.parse_utils import (
    VALID_TOOLS,
    validate_plan,
    validate_plan_all_errors,
)
from agentops_assessment.agent.prompts import (
    OA_JUDGE_SYSTEM,
    PLANNER_SYSTEM_PROMPT,
    build_planner_prompt,
)
from agentops_assessment.agent.real_llm import LLMProtocol, create_llm
from agentops_assessment.agent.tools import ToolRegistry

MAX_PLANNER_RETRIES = 3

# ---------------------------------------------------------------------------
# OpenAI function calling 工具定义 -- 让 LLM 以 tool_call 提交计划
# ---------------------------------------------------------------------------
PLAN_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "save_plan",
        "description": "提交分析计划。调用此工具来提交你生成的工具调用计划。",
        "parameters": {
            "type": "object",
            "required": ["sku", "intent", "steps"],
            "properties": {
                "sku": {
                    "type": "string",
                    "description": "从用户指令中提取的商品编号。如果用户没有指定 SKU，传 null。",
                },
                "intent": {
                    "type": "string",
                    "enum": ["analyze_and_approve", "analyze_only"],
                    "description": "用户意图。analyze_and_approve = 分析并生成审批建议；analyze_only = 只分析不审批。",
                },
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id", "tool", "depends_on", "input_template"],
                        "properties": {
                            "id": {"type": "string", "description": "步骤编号，如 step_1, step_2"},
                            "tool": {"type": "string", "description": "工具名"},
                            "depends_on": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "依赖的步骤 ID 列表，无依赖则为空数组",
                            },
                            "input_template": {
                                "type": "object",
                                "description": "该工具的调用参数。值可以是字面量字符串、$step_X.field（上游输出引用）、$context.xxx（上下文引用）。",
                            },
                        },
                    },
                    "description": "工具调用步骤列表，按执行顺序排列。",
                },
            },
        },
    },
}

# ---------------------------------------------------------------------------
# 参数模板表 -- 每个工具的 input_template 由这里决定，不经过 LLM
# ---------------------------------------------------------------------------
# 每个工具的合法参数名（不含 auto_params，那些由 executor 注入）
VALID_TOOL_PARAMS: dict[str, set[str]] = {
    "erp.get_inventory": {"sku"},
    "bi.get_sales": {"sku"},
    "knowledge.search": {"query", "top_k", "user_permissions"},
    "supplier.get_risk": {"supplier_id"},
    "oa.create_approval_draft": {"sku", "approval_type"},
}

TOOL_PARAM_TEMPLATES: dict[str, dict[str, Any]] = {
    "erp.get_inventory": {"sku": ""},
    "bi.get_sales": {"sku": ""},
    "knowledge.search": {"query": "", "user_permissions": "$context.permissions", "top_k": 3},
    "supplier.get_risk": {"supplier_id": ""},
    "oa.create_approval_draft": {"sku": "", "approval_type": "inventory_replenishment"},
}


_NO_OA_PATTERN = re.compile(
    r"(?:只分析|不[需用要]创建|不[需用要]审批|不要[审创]|分析[即可]|"
    r"analysis.only|no\s+(?:approval|oa|draft))",
    re.IGNORECASE,
)


def _user_rejects_oa(prompt: str) -> bool:
    """正则快速判断（仅 fallback 使用）。"""
    return bool(_NO_OA_PATTERN.search(prompt))


# ---------------------------------------------------------------------------
# OA 意图判定 -- LLM judge，ReAct + function calling
# ---------------------------------------------------------------------------
OA_JUDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "judge_oa_intent",
        "description": "判断用户是否需要创建审批草稿。",
        "parameters": {
            "type": "object",
            "required": ["should_have_oa"],
            "properties": {
                "should_have_oa": {
                    "type": "boolean",
                    "description": "true=用户需要审批，false=用户不需要审批。",
                },
            },
        },
    },
}

OA_JUDGE_MAX_RETRIES = 3


def _validate_step_params(
    steps: list[dict[str, Any]],
) -> tuple[bool, str]:
    """校验每个步骤的 input_template 参数名是否合法。

    只允许使用 VALID_TOOL_PARAMS 中定义的参数名和占位符（$step_X / $context）。
    """
    for i, step in enumerate(steps):
        tool = step.get("tool", "")
        allowed = VALID_TOOL_PARAMS.get(tool)
        if not allowed:
            continue  # 未知工具，由 validate_plan 兜底
        template = step.get("input_template")
        if not template or not isinstance(template, dict):
            continue
        for key in template:
            if key not in allowed:
                return (
                    False,
                    f"steps[{i}] 的 {tool} 包含未知参数 '{key}'，"
                    f"合法参数: {sorted(allowed)}",
                )
    return True, ""


def _fill_input_templates(steps: list[PlanStep], sku: str) -> list[PlanStep]:
    """后处理：为没有 input_template 的步骤自动填充参数。

    如果步骤已有 LLM 生成的 input_template（非空 dict），跳过。
    否则根据 TOOL_PARAM_TEMPLATES 填充，sku 和 supplier_id 等运行时值用占位符。
    """
    for i, step in enumerate(steps):
        # LLM 已生成 input_template 的步骤，跳过
        if step.input_template:
            continue
        template = TOOL_PARAM_TEMPLATES.get(step.tool_name, {}).copy()
        # 填入 sku（从 LLM 输出或 fallback 中提取）
        if "sku" in template:
            template["sku"] = sku
        # supplier_id 依赖 erp 步骤的输出
        if step.tool_name == "supplier.get_risk" and step.depends_on:
            erp_step_id = step.depends_on[0]
            template["supplier_id"] = f"${erp_step_id}.supplier_id"
        # query 如果是空的，用默认值（后续可以让 LLM 生成更精确的 query）
        if "query" in template and not template["query"]:
            template["query"] = "库存异常处理规则"
        steps[i] = PlanStep(
            id=step.id,
            tool_name=step.tool_name,
            description=step.description,
            input_template=template,
            depends_on=step.depends_on,
        )
    return steps


@dataclass
class PlanStep:
    """工具执行计划的单个步骤。

    由 Planner 生成，Executor 消费。Planner 只决定"调哪些工具、什么顺序、
    什么依赖"，input_template 由后处理根据 tool_name 自动填充。
    运行时状态（status/output/error）由 Executor 维护在 StepState 中。
    """

    id: str
    tool_name: str
    description: str
    input_template: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)  # 依赖的 step id


class Planner:
    def __init__(
        self,
        llm: LLMProtocol | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.llm = llm or create_llm()
        self.registry = registry

    def create_plan(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
    ) -> list[PlanStep]:
        """为业务请求创建多步骤工具计划。

        优先使用 OpenAI function calling（tool_choice=required）让 LLM
        以结构化 tool_call 提交计划。如果 LLM 不支持 function calling
        或校验失败，回退到原始 JSON 文本模式重试。
        全部失败则 fallback。
        """
        ctx = context or {}
        permissions = ctx.get("permissions", [])

        error_feedback = ""
        for _attempt in range(MAX_PLANNER_RETRIES):
            user_prompt = build_planner_prompt(
                prompt, ctx, list(VALID_TOOLS),
                error_feedback,
                registry=self.registry,
            )

            # 判断 LLM 是否支持 function calling（RealLLM 支持）
            tools = [PLAN_TOOL_SCHEMA] if self._supports_tool_calls() else None
            llm_kwargs = {"system_prompt": PLANNER_SYSTEM_PROMPT}
            if tools:
                llm_kwargs["tools"] = tools
            response = self.llm.complete(user_prompt, **llm_kwargs)

            # 解析 LLM 输出
            data = self._parse_llm_response(response)
            if data is None:
                error_feedback = "输出不是有效 JSON，请只输出一个 JSON 对象。"
                continue

            # 收集所有校验错误
            all_errors: list[str] = []
            all_errors.extend(validate_plan_all_errors(data, permissions))
            param_valid, param_error = _validate_step_params(data.get("steps", []))
            if not param_valid:
                all_errors.append(param_error)

            if all_errors:
                error_feedback = "计划存在以下问题:\n" + "\n".join(
                    f"- {e}" for e in all_errors
                )
                continue

            # OA 意图校验：计划包含 OA 步骤时，用 LLM judge 判定用户真实意图
            has_oa_step = any(
                s.get("tool") == "oa.create_approval_draft"
                for s in data.get("steps", [])
            )
            if has_oa_step and not self._judge_needs_oa(prompt):
                error_feedback = (
                    "用户实际意图不需要创建审批（OA），请移除 oa.create_approval_draft 步骤，"
                    "并将 intent 改为 analyze_only。"
                )
                continue

            return self._build_plan_steps(data)

        # 所有重试都失败，使用 fallback
        return self._fallback_plan(prompt, permissions)

    def _supports_tool_calls(self) -> bool:
        """检查当前 LLM 是否支持 function calling。"""
        return hasattr(self.llm, "client") and hasattr(self.llm.client, "chat")

    def _judge_needs_oa(self, prompt: str) -> bool:
        """用轻量级 LLM judge 判断用户是否需要审批。

        ReAct 模式：function calling 输出 true/false，解析失败则反馈重试，
        最多 OA_JUDGE_MAX_RETRIES 次。全部失败则保守放行（True）。
        不支持 function calling 时退化为正则判断。
        """
        if not self._supports_tool_calls():
            return not _user_rejects_oa(prompt)

        error_feedback = ""
        for _ in range(OA_JUDGE_MAX_RETRIES):
            judge_prompt = f"用户请求: {prompt}"
            if error_feedback:
                judge_prompt += f"\n{error_feedback}"

            llm_kwargs = {"system_prompt": OA_JUDGE_SYSTEM, "tools": [OA_JUDGE_TOOL]}
            response = self.llm.complete(judge_prompt, **llm_kwargs)

            text = response.get("text", "")
            parsed = text if isinstance(text, dict) else None
            if parsed is None and isinstance(text, str):
                try:
                    parsed = json.loads(text)
                except (json.JSONDecodeError, ValueError):
                    pass

            if isinstance(parsed, dict) and "should_have_oa" in parsed:
                return parsed["should_have_oa"]

            error_feedback = "输出格式错误，请调用 judge_oa_intent 工具，参数 should_have_oa 为布尔值。"

        return True

    def _parse_llm_response(self, response: dict[str, Any]) -> dict[str, Any] | None:
        """解析 LLM 响应。

        function calling 模式下 response["text"] 已经是 dict。
        原始 JSON 模式下需要 extract_json 解析文本。
        """
        text = response["text"]
        if isinstance(text, dict):
            return text
        # 回退到 JSON 文本解析
        from agentops_assessment.agent.parse_utils import extract_json
        return extract_json(text)

    def _build_plan_steps(self, data: dict[str, Any]) -> list[PlanStep]:
        """从 LLM 输出的 JSON 构建 list[PlanStep]。

        如果 LLM 生成了 input_template，直接使用；
        否则由 _fill_input_templates 后处理填充。
        """
        sku = data.get("sku") or ""
        steps = []

        for raw_step in data.get("steps", []):
            raw_template = raw_step.get("input_template")
            has_valid_template = isinstance(raw_template, dict) and len(raw_template) > 0
            steps.append(
                PlanStep(
                    id=raw_step.get("id", ""),
                    tool_name=raw_step.get("tool", ""),
                    description=f"执行 {raw_step.get('tool', '')}",
                    input_template=raw_template if has_valid_template else {},
                    depends_on=raw_step.get("depends_on", []),
                )
            )

        # 对没有 input_template 的步骤，用后处理填充
        return _fill_input_templates(steps, sku)

    def _fallback_plan(self, prompt: str, permissions: list[str]) -> list[PlanStep]:
        """ReAct 循环全部失败时的兜底计划。

        用正则从 prompt 中提取 SKU，组装默认全链路计划。
        input_template 由后处理自动填充。
        """
        match = re.search(r"SKU[-\s]?\w+", prompt, re.IGNORECASE)
        sku = match.group(0).upper().replace(" ", "-") if match else ""
        has_sku = bool(sku)

        steps = []

        if has_sku:
            steps = [
                PlanStep(id="step_1", tool_name="erp.get_inventory",
                         description="查询库存", depends_on=[]),
                PlanStep(id="step_2", tool_name="bi.get_sales",
                         description="查询销售预测", depends_on=[]),
                PlanStep(id="step_3", tool_name="knowledge.search",
                         description="查询知识库", depends_on=[]),
                PlanStep(id="step_4", tool_name="supplier.get_risk",
                         description="查询供应商风险", depends_on=["step_1"]),
            ]
            # 只在用户有权限且未明确拒绝审批时才追加 OA 步骤
            if "oa:approval:write" in permissions and not _user_rejects_oa(prompt):
                steps.append(
                    PlanStep(id="step_5", tool_name="oa.create_approval_draft",
                             description="创建审批草稿",
                             depends_on=["step_1", "step_2", "step_3", "step_4"])
                )
        else:
            steps = [
                PlanStep(id="step_1", tool_name="knowledge.search",
                         description="查询知识库", depends_on=[]),
            ]

        return _fill_input_templates(steps, sku)
