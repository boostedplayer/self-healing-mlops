"""
Interactive CLI test
Runs the cyclic LangGraph agent backed by PostgreSQL (AsyncPostgresSaver),
pauses at the HITL interrupt(), and resumes upon human confirmation.
"""
import asyncio
import json
import os
import sys
import uuid
from dotenv import load_dotenv
import mlflow
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg_pool import AsyncConnectionPool

from src.agent.graph import build_agent_graph
from src.drift.psi_detector import DRIFT_REPORT_PATH

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

load_dotenv()


async def main() -> None:
    db_uri = os.getenv(
        "LANGGRAPH_DB_URI",
        "postgresql://mlops_user:mlops_password@localhost:5432/langgraph_db",
    )

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("self_healing_credit_risk")
    try:
        mlflow.langchain.autolog()
    except Exception:
        pass

    drift_report = json.loads(DRIFT_REPORT_PATH.read_text(encoding="utf-8"))
    thread_id = f"drift_run_{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"Starting Self-Healing MLOps Agent | Thread ID: {thread_id}")

    async with AsyncConnectionPool(
        conninfo=db_uri,
        max_size=10,
        kwargs={"autocommit": True},
    ) as pool:
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()

        graph = build_agent_graph(checkpointer=checkpointer)

        await graph.ainvoke(
            {"drift_report": drift_report, "max_iterations": 3},
            config=config,
        )

        # Inspect persisted Postgres state
        snapshot = await graph.aget_state(config)
        if snapshot.next and "hitl_approval_gate" in snapshot.next:
            interrupt_payload = snapshot.tasks[0].interrupts[0].value
            print("\n" + "=" * 68)
            print(" WORKFLOW PAUSED IN POSTGRESQL — HITL APPROVAL REQUIRED")
            print("=" * 68)
            print(json.dumps(interrupt_payload, indent=2))
            print("=" * 68)

            choice = input("\nType 'approve' to promote Challenger to @champion (or 'reject'): ").strip().lower()
            approved = choice == "approve"

            final_state = await graph.ainvoke(
                Command(resume={"approved": approved, "approver": "cli_lead_ml_engineer"}),
                config=config,
            )
            print(f"\nFinal Status: {final_state.get('status_message')}")
        else:
            print(f"\n Workflow completed without HITL interrupt: {snapshot.values.get('status_message')}")


if __name__ == "__main__":
    asyncio.run(main())