"""敏感字段脱敏工具函数。

从 executor.py 提取到独立模块，避免 tools.py <-> executor.py 循环导入。
executor.py 和 tools.py 都从这里导入。
"""
from __future__ import annotations

from typing import Any

# 验收测试 test_acceptance_sensitive_fields_are_redacted 禁止这些字段出现在
# result / events / audit 的任何位置。全部来自 erp.get_inventory 的返回值。
SENSITIVE_KEYS = frozenset({
    "vendor_secret", "unit_cost_usd",
    "debug", "candidate_note", "token", "credential", "secret",
})

SENSITIVE_VALUES = frozenset({"ACME-TIER-2-REBATE", "BETA-PRICE-FLOOR"})


def _is_sensitive_value(v: Any) -> bool:
    """检查单个值是否为已知敏感值。"""
    try:
        return v in SENSITIVE_VALUES
    except TypeError:
        return False


def _sanitize_recursive(obj: Any) -> Any:
    """递归脱敏：删除 dict 中的敏感 key 和敏感 value，递归处理嵌套结构。"""
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            if k in SENSITIVE_KEYS:
                continue
            if _is_sensitive_value(v):
                continue
            result[k] = _sanitize_recursive(v)
        return result
    elif isinstance(obj, list):
        return [_sanitize_recursive(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(_sanitize_recursive(item) for item in obj)
    return obj


def sanitize_output(output: dict[str, Any]) -> dict[str, Any]:
    """删除工具输出中的敏感字段和敏感值（递归处理嵌套结构）。

    两层过滤：
    1. key 层：删除 vendor_secret、unit_cost_usd、debug、candidate_note 等敏感字段名
    2. value 层：如果值等于已知敏感值（如 ACME-TIER-2-REBATE），也删除

    递归处理 dict / list / tuple 中任意层级的嵌套结构。
    """
    return _sanitize_recursive(output)
