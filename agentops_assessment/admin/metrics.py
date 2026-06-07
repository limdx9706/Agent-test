from __future__ import annotations

import sqlite3
from collections import Counter

from agentops_assessment.backend import database


def build_dashboard(conn: sqlite3.Connection) -> dict:
    task_count = conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"]
    run_count = conn.execute("SELECT COUNT(*) AS c FROM runs").fetchone()["c"]
    failed_count = conn.execute(
        "SELECT COUNT(*) AS c FROM runs WHERE status = 'failed'"
    ).fetchone()["c"]
    completed_count = conn.execute(
        "SELECT COUNT(*) AS c FROM runs WHERE status = 'completed'"
    ).fetchone()["c"]
    token_cost = conn.execute("SELECT COALESCE(SUM(token_cost), 0) AS c FROM runs").fetchone()[
        "c"
    ]
    events = conn.execute("SELECT tool_name FROM run_events WHERE tool_name IS NOT NULL").fetchall()
    tool_counts = Counter(row["tool_name"] for row in events)

    # 平均耗时（秒）：仅计算已完成的 run
    avg_duration = conn.execute(
        """
        SELECT AVG(
            (julianday(finished_at) - julianday(started_at)) * 86400
        ) AS avg_sec
        FROM runs
        WHERE started_at IS NOT NULL AND finished_at IS NOT NULL
        """
    ).fetchone()["avg_sec"]

    # 最近 5 次失败
    recent_failures = conn.execute(
        """
        SELECT id, task_id, error, created_at
        FROM runs
        WHERE status = 'failed'
        ORDER BY created_at DESC
        LIMIT 5
        """
    ).fetchall()

    # 队列健康度：当前排队中的 run 数量
    queued_count = conn.execute(
        "SELECT COUNT(*) AS c FROM runs WHERE status = 'queued'"
    ).fetchone()["c"]

    return {
        "task_count": task_count,
        "run_count": run_count,
        "completed_count": completed_count,
        "failed_count": failed_count,
        "failure_rate": failed_count / run_count if run_count else 0,
        "token_cost": token_cost,
        "tool_call_counts": dict(tool_counts),
        "average_run_seconds": round(avg_duration, 2) if avg_duration else 0,
        "recent_failures": [
            {"run_id": row["id"], "task_id": row["task_id"],
             "error": row["error"], "created_at": row["created_at"]}
            for row in recent_failures
        ],
        "queued_count": queued_count,
        "generated_at": database.now_iso(),
    }
