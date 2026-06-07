from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentops_assessment.integrations.bi import BIClient
from agentops_assessment.integrations.erp import ERPClient
from agentops_assessment.integrations.exceptions import TransientIntegrationError
from agentops_assessment.integrations.oa import OAClient
from agentops_assessment.integrations.third_party import SupplierRiskClient
from agentops_assessment.rag.search import KnowledgeIndex

ToolCallable = Callable[[dict[str, Any]], dict[str, Any]]


class ToolRegistry:
    def __init__(self, retry_attempts: int = 1) -> None:
        self.retry_attempts = retry_attempts
        self._tools: dict[str, ToolCallable] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self.last_call_attempts: dict[str, int] = {}

    def register(
        self,
        name: str,
        func: ToolCallable,
        description: str = "",
        params: dict[str, str] | None = None,
        returns: list[str] | None = None,
        auto_params: dict[str, str] | None = None,
        example: dict[str, Any] | None = None,
    ) -> None:
        self._tools[name] = func
        self._meta[name] = {
            "name": name,
            "description": description,
            "params": params or {},
            "returns": returns or [],
            "auto_params": auto_params or {},
            "example": example or {},
        }

    def get_auto_params(self, name: str) -> dict[str, str]:
        """返回指定工具的自动注入参数映射。key=参数名, value=$context 字段路径。"""
        meta = self._meta.get(name, {})
        return meta.get("auto_params", {})

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """返回所有工具的元数据列表（不含 auto_params），供 Planner 提示词使用。"""
        result = []
        for meta in self._meta.values():
            schema = {k: v for k, v in meta.items() if k != "auto_params"}
            result.append(schema)
        return result

    def get_function_calling_schemas(self) -> list[dict[str, Any]]:
        """生成 OpenAI function calling 格式的工具 schema，供 SmartExecutor 使用。

        - auto_params（如 user_permissions）不暴露给 LLM，由运行时注入
        - returns 信息拼入 description 帮助 LLM 了解工具产出
        - 所有参数都标记为 required（LLM 必须提供）
        """
        schemas = []
        for meta in self._meta.values():
            params_meta = meta.get("params", {})
            auto_params = set(meta.get("auto_params", {}).keys())

            # 过滤掉 auto_params，构建 properties
            properties: dict[str, Any] = {}
            required: list[str] = []
            for param_name, param_desc in params_meta.items():
                if param_name in auto_params:
                    continue
                # 从描述推断类型：'int - ...' -> integer，其余 -> string
                ptype = "integer" if isinstance(param_desc, str) and param_desc.startswith("int") else "string"
                properties[param_name] = {
                    "type": ptype,
                    "description": param_desc,
                }
                required.append(param_name)

            # 拼接 returns 信息到 description
            desc = meta.get("description", "")
            returns = meta.get("returns", [])
            if returns:
                desc += f"。返回字段: {', '.join(returns)}"

            schema = {
                "type": "function",
                "function": {
                    "name": meta["name"],
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }
            schemas.append(schema)
        return schemas

    @classmethod
    def with_default_clients(
        cls,
        fixtures_dir: str | Path = "fixtures",
        retry_attempts: int = 1,
        supplier_fail_first: bool = False,
    ) -> "ToolRegistry":
        registry = cls(retry_attempts=retry_attempts)
        fixtures = Path(fixtures_dir)
        erp = ERPClient(fixtures / "business" / "erp_inventory.json")
        bi = BIClient(fixtures / "business" / "bi_sales.json")
        oa = OAClient(fixtures / "business" / "oa_rules.json")
        supplier = SupplierRiskClient(
            fixtures / "business" / "supplier_risk.json",
            fail_first=supplier_fail_first,
        )
        knowledge = KnowledgeIndex()

        registry.register(
            "erp.get_inventory",
            lambda args: erp.get_inventory(args["sku"]),
            description="查询 ERP 库存数据",
            params={"sku": "string - 商品编号"},
            returns=["sku", "name", "warehouse", "current_stock", "safety_stock",
                     "stock_gap", "supplier_id"],
            example={"sku": "SKU-001"},
        )
        registry.register(
            "bi.get_sales",
            lambda args: bi.get_sales(args["sku"]),
            description="查询 BI 销量与预测",
            params={"sku": "string - 商品编号"},
            returns=["sku", "weekly_units", "avg_daily_units_14d",
                     "forecast_units_next_14d", "sales_usd_14d", "stockout_risk"],
            example={"sku": "SKU-001"},
        )
        registry.register(
            "oa.create_approval_draft",
            oa.create_approval_draft,
            description="创建 OA 审批草稿",
            params={"sku": "string - 商品编号",
                    "approval_type": "string - 审批类型，默认 inventory_replenishment"},
            returns=["approval_draft_id", "status", "approval_type",
                     "required_approver_role"],
            example={"sku": "SKU-001", "approval_type": "inventory_replenishment"},
        )
        registry.register(
            "supplier.get_risk",
            lambda args: supplier.get_supplier_risk(args["supplier_id"]),
            description="查询供应商风险评级",
            params={"supplier_id": "string - 供应商编号，来自 erp.get_inventory 返回的 supplier_id"},
            returns=["supplier_id", "risk_level", "lead_time_days",
                     "recent_delay_count", "recommended_buffer_days"],
            example={"supplier_id": "$step_1.supplier_id"},
        )
        registry.register(
            "knowledge.search",
            lambda args: knowledge.search(
                args["query"],
                user_permissions=args.get("user_permissions", []),
                top_k=args.get("top_k", 3),
            ),
            description="搜索知识库文档",
            params={"query": "string - 搜索关键词",
                    "top_k": "int - 返回条数，默认3"},
            returns=["answer", "citations", "filtered_doc_ids"],
            auto_params={"user_permissions": "$context.permissions"},
            example={"query": "库存补货策略", "top_k": 3},
        )
        return registry

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"未知工具: {name}")

        attempts = 0
        last_error: Exception | None = None
        max_attempts = max(1, self.retry_attempts)
        for _ in range(max_attempts):
            attempts += 1
            self.last_call_attempts[name] = attempts
            try:
                result = self._tools[name](args)
                # 源头脱敏：在工具返回时立即清理敏感字段（executor 还会再清理一次）
                from agentops_assessment.agent.sanitize import sanitize_output
                if isinstance(result, dict):
                    result = sanitize_output(result)
                return result
            except TransientIntegrationError as exc:
                last_error = exc
                continue
        if last_error:
            raise last_error
        raise RuntimeError(f"工具失败但没有抛出明确异常: {name}")
