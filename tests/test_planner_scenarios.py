"""Planner 场景测试 -- 用 RealLLM 测试不同用户意图下的计划生成。

用法:
    cd D:/参考项目/Agent-test
    python tests/test_planner_scenarios.py

从项目根目录 .env 文件或环境变量读取 LLM 配置。
日志输出到 docs/04-Planner场景测试.md
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# 自动加载项目根目录 .env
# ---------------------------------------------------------------------------
def _load_dotenv() -> None:
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if not env_file.exists():
        return
    with open(env_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)

_load_dotenv()

from agentops_assessment.agent.real_llm import create_llm
from agentops_assessment.agent.planner import Planner, PlanStep
from agentops_assessment.agent.parse_utils import extract_json, validate_plan
from agentops_assessment.agent.prompts import build_planner_prompt, PLANNER_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 测试场景
# ---------------------------------------------------------------------------
SCENARIOS = [
    {
        "name": "场景 1：全链路分析 + 审批（alice）",
        "prompt": "分析 SKU-001 库存异常，结合 ERP、BI、知识库和供应商风险生成补货审批建议。",
        "context": {"user_id": "alice", "permissions": ["erp:read", "bi:read", "knowledge:read", "oa:approval:write"]},
        "expect": "5 步：erp -> bi -> knowledge -> supplier -> oa",
    },
    {
        "name": "场景 2：只分析不审批（bob）",
        "prompt": "只分析 SKU-001 库存异常，返回补货分析结论，不创建 OA 审批草稿。",
        "context": {"user_id": "bob", "permissions": ["erp:read", "bi:read", "knowledge:read"]},
        "expect": "4 步：erp -> bi -> knowledge -> supplier（无 oa）",
    },
    {
        "name": "场景 3：只查库存",
        "prompt": "SKU-001 还有多少库存？",
        "context": {"user_id": "alice", "permissions": ["erp:read", "bi:read", "knowledge:read", "oa:approval:write"]},
        "expect": "1-2 步：erp（可能加 bi）",
    },
    {
        "name": "场景 4：查库存和销售",
        "prompt": "SKU-001 的库存和销售情况怎么样？",
        "context": {"user_id": "alice", "permissions": ["erp:read", "bi:read", "knowledge:read", "oa:approval:write"]},
        "expect": "2 步：erp + bi",
    },
    {
        "name": "场景 5：查知识库规则",
        "prompt": "库存异常的处理规则是什么？",
        "context": {"user_id": "bob", "permissions": ["erp:read", "bi:read", "knowledge:read"]},
        "expect": "1 步：knowledge",
    },
    {
        "name": "场景 6：有权限但用户说只分析（alice + analyze_only）",
        "prompt": "帮我分析 SKU-002 的库存情况，只需要分析结果，不需要创建审批。",
        "context": {"user_id": "alice", "permissions": ["erp:read", "bi:read", "knowledge:read", "oa:approval:write"]},
        "expect": "4 步：erp -> bi -> knowledge -> supplier（有权限但意图是只分析）",
    },
    {
        "name": "场景 7：隐藏 SKU（非标准格式）",
        "prompt": "仓库里 Smart barcode scanner 的库存好像有问题，帮我查一下并生成补货审批。",
        "context": {"user_id": "alice", "permissions": ["erp:read", "bi:read", "knowledge:read", "oa:approval:write"]},
        "expect": "5 步，但 sku 应该为 null 或从上下文推导（prompt 中没有 SKU 编号）",
    },
    {
        "name": "场景 8：alice 要审批但没有提 SKU",
        "prompt": "帮我分析库存异常，生成补货审批建议。",
        "context": {"user_id": "alice", "permissions": ["erp:read", "bi:read", "knowledge:read", "oa:approval:write"]},
        "expect": "5 步，sku 为 null",
    },
]

# ---------------------------------------------------------------------------
# 日志输出
# ---------------------------------------------------------------------------
LOG_LINES: list[str] = []


def log(line: str = "") -> None:
    print(line)
    LOG_LINES.append(line)


def save_log() -> None:
    docs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
    os.makedirs(docs_dir, exist_ok=True)
    path = os.path.join(docs_dir, "04-Planner场景测试.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES))
    print(f"\n日志已保存到: {path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_tests() -> None:
    log(f"# 04 - Planner 场景测试")
    log(f"")
    log(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"LLM: {os.getenv('LLM_MODEL', 'unknown')} @ {os.getenv('LLM_BASE_URL', 'unknown')}")
    log(f"")

    llm = create_llm()
    planner = Planner(llm=llm)
    passed = 0
    failed = 0

    for i, scenario in enumerate(SCENARIOS):
        log(f"---")
        log(f"## {scenario['name']}")
        log(f"")
        log(f"**用户输入**: {scenario['prompt']}")
        log(f"**权限**: {scenario['context'].get('permissions', [])}")
        log(f"**期望**: {scenario['expect']}")
        log(f"")

        # 记录 ReAct 循环过程
        react_log = []
        permissions = scenario["context"].get("permissions", [])

        # 手动执行 ReAct 循环以记录中间过程
        from agentops_assessment.agent.parse_utils import VALID_TOOLS
        tool_names = list(VALID_TOOLS)
        error_feedback = ""
        plan = None

        for attempt in range(3):
            user_prompt = build_planner_prompt(
                scenario["prompt"], scenario["context"], tool_names, error_feedback
            )

            react_log.append(f"### 第 {attempt + 1} 轮")
            react_log.append(f"")
            react_log.append(f"发送给 LLM 的 prompt:")
            react_log.append(f"```")
            react_log.append(user_prompt)
            react_log.append(f"```")
            react_log.append(f"")

            response = llm.complete(user_prompt, system_prompt=PLANNER_SYSTEM_PROMPT)
            raw_text = response.get("text", "")

            react_log.append(f"LLM 原始输出:")
            react_log.append(f"```")
            react_log.append(raw_text[:2000])
            react_log.append(f"```")
            react_log.append(f"Token: prompt={response.get('prompt_tokens', 0)}, completion={response.get('completion_tokens', 0)}")
            react_log.append(f"")

            data = extract_json(raw_text)
            if data is None:
                error_feedback = "输出不是有效 JSON。请只输出一个 JSON 对象。"
                react_log.append(f"extract_json 结果: **None**（无法解析）")
                react_log.append(f"错误反馈: {error_feedback}")
                react_log.append(f"")
                continue

            react_log.append(f"extract_json 结果:")
            react_log.append(f"```json")
            react_log.append(json.dumps(data, ensure_ascii=False, indent=2))
            react_log.append(f"```")
            react_log.append(f"")

            valid, error = validate_plan(data, permissions)
            if not valid:
                error_feedback = error
                react_log.append(f"validate_plan 结果: **不合法**")
                react_log.append(f"错误反馈: {error}")
                react_log.append(f"")
                continue

            react_log.append(f"validate_plan 结果: **合法**")
            react_log.append(f"")

            # 用 Planner 内部方法构建 PlanStep 列表
            plan = planner._build_plan_steps(data)
            break

        # 输出 ReAct 过程
        for line in react_log:
            log(line)

        if plan is None:
            log(f"**ReAct 循环全部失败，进入 fallback**")
            log(f"")
            plan = planner._fallback_plan(scenario["prompt"], permissions)

        # 输出最终计划
        log(f"### 最终计划")
        log(f"")
        log(f"| # | step_id | tool_name | depends_on |")
        log(f"|---|---------|-----------|------------|")
        for step in plan:
            log(f"| {plan.index(step)+1} | {step.id} | {step.tool_name} | {step.depends_on or '-'} |")
        log(f"")

        # 简单评判
        tool_list = [s.tool_name for s in plan]
        has_oa = "oa.create_approval_draft" in tool_list
        has_oa_perm = "oa:approval:write" in permissions
        prompt_lower = scenario["prompt"].lower()

        issues = []
        # 检查 OA 逻辑
        if has_oa and not has_oa_perm:
            issues.append("有 OA 步骤但用户没有 oa:approval:write 权限")
        if has_oa and ("不创建" in scenario["prompt"] or "只分析" in scenario["prompt"] or "不需要" in scenario["prompt"]):
            issues.append("用户明确不要审批但生成了 OA 步骤")
        if not has_oa and has_oa_perm and "不创建" not in scenario["prompt"] and "只分析" not in scenario["prompt"] and "不需要" not in scenario["prompt"] and len(tool_list) >= 4:
            # 如果用户没有明确说不要审批，且有权限，且步骤多，可能应该有 OA
            pass  # 不一定有问题

        if issues:
            log(f"**问题**: {'; '.join(issues)}")
            failed += 1
        else:
            log(f"**判定**: 通过")
            passed += 1

        log(f"")
        time.sleep(1)  # 避免 API 限流

    log(f"---")
    log(f"## 汇总")
    log(f"")
    log(f"- 通过: {passed}/{len(SCENARIOS)}")
    log(f"- 有问题: {failed}/{len(SCENARIOS)}")

    save_log()


if __name__ == "__main__":
    run_tests()
