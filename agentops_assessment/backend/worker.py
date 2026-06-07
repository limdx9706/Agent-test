"""后台任务执行入口 -- 串联 Planner -> Executor -> DB 持久化。"""
from __future__ import annotations

from agentops_assessment.agent.real_llm import create_llm
from agentops_assessment.agent.executor import Executor
from agentops_assessment.agent.planner import Planner
from agentops_assessment.agent.state import InMemoryRunStateStore
from agentops_assessment.agent.tools import ToolRegistry
from agentops_assessment.backend import database
from agentops_assessment.backend.seed import fixtures_dir


def execute_run(run_id: str) -> None:
    """后台执行入口。

    流程：
    1. 从 DB 读取 run + task + user
    2. Planner 根据用户 prompt 生成工具执行计划
    3. Executor 按计划逐步执行
    4. 持久化结果、事件、审计日志到 DB
    """
    with database.connect() as conn:
        database.init_db(conn)
        now = database.now_iso()

        # 1. 读取关联数据
        run = conn.execute(
            "SELECT * FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if not run:
            return

        task = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (run["task_id"],)
        ).fetchone()
        if not task:
            return

        user = conn.execute(
            "SELECT * FROM users WHERE id = ?", (run["requested_by"],)
        ).fetchone()
        if not user:
            return

        # 2. 更新状态为 running
        conn.execute(
            "UPDATE runs SET status = ?, started_at = ? WHERE id = ?",
            ("running", now, run_id),
        )
        conn.commit()

        try:
            # 3. 创建组件
            registry = ToolRegistry.with_default_clients(fixtures_dir=fixtures_dir())
            llm = create_llm()
            planner = Planner(llm=llm, registry=registry)
            executor = Executor(registry=registry, state_store=InMemoryRunStateStore(), llm=llm)

            context = {
                "user_id": user["id"],
                "permissions": database.decode_json(user["permissions_json"], []),
                "original_prompt": task["prompt"],
            }

            # 4. Planner 生成计划
            plan = planner.create_plan(
                prompt=task["prompt"],
                context=context,
            )

            # 记录计划生成事件
            token_cost = 0

            # 5. Executor 执行计划
            result_state = executor.execute(run_id, plan, context)

            # 6. 持久化每步事件到 run_events
            for step in result_state.steps:
                payload: dict = {}
                if step.status == "completed" and step.output:
                    payload = {"status": "success"}
                elif step.status == "failed":
                    payload = {"status": "error", "error_summary": step.error or ""}
                elif step.status == "skipped":
                    payload = {"status": "skipped", "reason": step.error or ""}

                database.insert_run_event(
                    conn,
                    run_id=run_id,
                    event_type="tool.call",
                    payload=payload,
                    tool_name=step.tool_name,
                )

            # 6b. OA 草稿成功时写入正式审计动作
            for step in result_state.steps:
                if step.tool_name == "oa.create_approval_draft" and step.status == "completed" and step.output:
                    database.insert_audit_log(
                        conn,
                        actor_id=user["id"],
                        action="approval.draft.create",
                        resource=run_id,
                        payload={
                            "task_id": task["id"],
                            "approval_draft_id": step.output.get("approval_draft_id"),
                            "approval_type": step.output.get("approval_type"),
                        },
                        decision="allow",
                    )

            # 7. 持久化最终结果
            now_finished = database.now_iso()
            conn.execute(
                """
                UPDATE runs
                SET status = ?, result_json = ?, error = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    result_state.status,
                    database.encode_json(result_state.result),
                    None if result_state.status == "completed" else "部分步骤执行失败",
                    now_finished,
                    run_id,
                ),
            )

            # 8. 审计日志
            database.insert_audit_log(
                conn,
                actor_id=user["id"],
                action="run.completed" if result_state.status == "completed" else "run.failed",
                resource=run_id,
                payload={"task_id": task["id"], "steps_total": len(plan)},
            )
            conn.commit()

        except Exception as exc:
            # 异常兜底：记录错误状态（脱敏，不暴露原始异常文本）
            now_finished = database.now_iso()
            error_summary = "执行过程中发生内部错误"
            conn.execute(
                "UPDATE runs SET status = ?, error = ?, finished_at = ? WHERE id = ?",
                ("failed", error_summary, now_finished, run_id),
            )
            database.insert_audit_log(
                conn,
                actor_id=run["requested_by"],
                action="run.failed",
                resource=run_id,
                payload={"error_summary": error_summary},
            )
            conn.commit()
