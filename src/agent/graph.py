"""
cyclic langgraph agent for autonomous drift diagnosis, sandbox retraining, ml flow
training and postgresSQL presisted HITL model pormotion

"""


import asyncio
import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.graph import END,START,StateGraph
from langgraph.types import interrupt
from sklearn.metrics import f1_score

from src.agent.state import AgentState, DriftDiagnosis, ExperimentPlan
from src.baseline.generate_data import DATA_DIR, FEATURES, TARGET
from src.baseline.train_champion import EXPERIMENT_NAME, MODEL_REGISTRY_NAME
from src.sandbox.executor import run_in_sandbox

load_dotenv()

MIN_F1_IMPROVEMENT = 0.02

def _get_llm(temperature:float = 0.2)->ChatGroq:
    return ChatGroq(
        model = os.getenv("GROQ_MODEL"),
        api_key =  os.getenv("GROQ_API_KEY"),
        temperature=temperature,
    )

def _emit_log(config: RunnableConfig, message: str)->None:
    """sends a live log line to an optional callback"""
    callback = config.get("configurable",{}).get("log_callback")
    if callback:
        callback(message)
    else:
        print(message)

def _evaluate_live_champion()->tuple[float,str]:
    """loads the current @champion from mlflow registry and evaluates it on drifted val data"""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
    client =MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_REGISTRY_NAME,"champion")
    champion_model = mlflow.sklearn.load_model(f"models:/{MODEL_REGISTRY_NAME}@champion")
    val_df =pd.read_csv(DATA_DIR/ "production_drifted_val.csv")
    preds = champion_model.predict(val_df[FEATURES])
    champ_f1 = round(float(f1_score(val_df[TARGET],preds)),4)
    return champ_f1,str(mv.version)

def drift_diagnoser_node(state:AgentState,config:RunnableConfig)-> dict[str,Any]:

    _emit_log(config,"\n[Node 1: Drift Diagnoser] Evaluating live @champion and analyzing PSI drift...")
    champion_f1,champion_version = _evaluate_live_champion()
    drift_report =state["drift_reports"]

    llm = _get_llm(temperature=0.1).with_structured_output(DriftDiagnosis)
    prompt = f"""
    You are a Senior MLOps Engineer diagnosing production data drift on a Credit Risk binary classifier.

    Current Production @champion (version {champion_version}) F1 on recent drifted validation data: {champion_f1}
    Features: {FEATURES}
    Target column: {TARGET} (binary 0/1)

    PSI Drift Report:
    {json.dumps(drift_report["feature_breakdown"], indent=2)}

    Critically drifted features (PSI >= 0.25): {drift_report["drifted_features"]}

    Diagnose what shifted and recommend a concrete modeling & feature-engineering strategy.
    """

    diagnosis : DriftDiagnosis = llm.invoke([
        SystemMessage(content="you are an expert MLOPS & tabular ML scientist"),
        HumanMessage(content=prompt),
    ])

    _emit_log(config, f"[Drift Diagnoser] Champion v{champion_version} F1 = {champion_f1:.4f}")
    _emit_log(config, f"[Drift Diagnoser] Strategy: {diagnosis.recommended_strategy}")

    return{
        "champion_f1":champion_f1,
        "champion_version":champion_version,
        "diagnosis":diagnosis.model_dump(),
        "iteration":0,
        "max_iterations":state.get("max_iteration",3),
        "experiment_history":[],
        "best_attempt":None,
        "challenger_beats_champion":False,
        "approval_status":"PENDING",
    }


def experiment_planner_node(state:AgentState,config:RunnableConfig)-> dict[str,Any]:
    next_iter =state.get("iteration",0)+1
    _emit_log(config, f"\n[Node 2: Experiment Planner] Designing Experiment Iteration {next_iter}/{state['max_iterations']}...")
    history_summary = [
        {
            "iteration": h["iteration"],
            "model_family": h["model_family"],
            "hypothesis": h["hypothesis"],
            "sandbox_success": h["sandbox_success"],
            "drifted_val_f1": h.get("drifted_val_f1"),
            "critic_feedback": h.get("critic_feedback"),
        }
        for h in state.get("experiment_history", [])
    ]
    llm = _get_llm(temperature=0.3).with_structured_output(ExperimentPlan)
    prompt = f"""
    Design Experiment Iteration {next_iter} to beat the production @champion model (current drifted val F1 = {state["champion_f1"]}).

    Drift Diagnosis:
    {json.dumps(state["diagnosis"], indent=2)}

    Previous Experiment Attempts (learn from failures and improve!):
    {json.dumps(history_summary, indent=2)}

    STRICT SANDBOX CONTRACT FOR `training_code`:
    1. Available libraries ONLY: numpy, pandas, scikit-learn, xgboost, lightgbm, scipy, joblib. (No network access!)
    2. Read training data from:   /workspace/data/production_drifted_train.csv
    Read validation data from: /workspace/data/production_drifted_val.csv
    3. Target column is: "{TARGET}". Raw input columns are: {FEATURES}.
    4. IMPORTANT: If you engineer new features, wrap your feature engineering inside a scikit-learn `Pipeline` with a custom `FunctionTransformer` (or `ColumnTransformer`) so the saved model accepts the raw 7 columns `{FEATURES}` directly at inference time!
    5. Print training progress / validation epochs clearly to stdout (e.g., verbose=10 or print statements).
    6. Compute `drifted_val_f1` (using `f1_score`) and `drifted_val_roc_auc` (using `roc_auc_score`) on `/workspace/data/production_drifted_val.csv`.
    7. Save metrics JSON to: `/workspace/output/metrics.json` with keys `drifted_val_f1` and `drifted_val_roc_auc`.
    8. Save the fitted model/pipeline to: `/workspace/output/model.joblib` using `joblib.dump(model, "/workspace/output/model.joblib")`.
    9. Output pure Python code in `training_code` with NO markdown fences (no ```python).
    """
    plan : ExperimentPlan = llm.invoke([
        SystemMessage(content="You are a Kaggle Grandmaster & Staff ML Engineer writing clean, bug-free Python scripts"),
        HumanMessage(content=prompt)
    ])

    _emit_log(config, f"[Experiment Planner] Model: {plan.model_family} | Hypothesis: {plan.hypothesis}")
    return {
        "iteration": next_iter,
        "current_plan": plan.model_dump(),
    }

async def sandboxed_trainer_node(state: AgentState, config: RunnableConfig) -> dict[str,Any]:
    iteration = state['iteration']
    plan = state['current_plan']
    _emit_log(config, f"\n[Node 3: Sandboxed Trainer] Launching --network none Docker container (Iter {iteration})..." f"\n[Node 3: Sandboxed Trainer] Launching --network none Docker container (Iter {iteration})...")

    sandbox_res = await asyncio.to_thread(
        run_in_sandbox,
        training_code=plan["training_code"],
        data_dir=DATA_DIR,
        timeout_sec=120,
        log_callback=lambda line:_emit_log(config,f"[sandbox]{line}"),
    )
    mlflow_run_id = None
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI","http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"agent_challenger_iter_{iteration}_{plan['model_family']}") as run:
        mlflow_run_id = run.info.run_id
        mlflow.log_params({
            "iteration":iteration,
            "model_family":plan['model_family'],
            "sandbox_run_id":sandbox_res.run_id,
            "duration_sec":sandbox_res.duration_sec,
        })
        mlflow.log_text(plan["training_code"],"generated_train.py")

        if sandbox_res.success and sandbox_res.metrics:
            numeric_metrics = {
                k: float(v) for k, v in sandbox_res.metrics.items() if isinstance(v,(int,float)) 
            }
            mlflow.log_metrics(numeric_metrics)
            if sandbox_res.model_path and sandbox_res.model_path.exists():
                mlflow.log_artifact(str(sandbox_res.model_path),artifact_path="sandbox_model")
            return {
                "last_sandbox_result":{
                    "sandbox_run_id":sandbox_res.run_id,
                    "success":sandbox_res.success,
                    "duration_sec":sandbox_res.duration_sec,
                    "metrics":sandbox_res.metrics,
                    "model_path":str(sandbox_res.model_path) if sandbox_res.model_path else None,
                    "error":sandbox_res.error,
                    "tail_logs":sandbox_res.logs[-15:],
                    "mlflow_run_id":mlflow_run_id,
                }
            }

def evaluator_critic_node(state: AgentState, config:RunnableConfig) -> dict[str,Any]:
        iteration = state['iteration']
        champion_f1 = state['champion_f1']
        plan = state['current_plan']
        res = state['last_sandbox_resut']
        history = list(state.get("experiment_history",[]))
        best_attempt = state.get("best_attempt")

        _emit_log(config, f"\n[Node 4: Evaluator & Critic] Evaluating Iteration {iteration}...")

        challenger_f1 = None
        challenger_auc = None
        beats_champion = False

        if not res["success"]:
            feedback = f"sandbox execution failed :{res['error']}. last logs: {res['tail_logs'][-5:]}"
            _emit_log(config, f"[Evaluator] Sandbox Failed: {res['error']}")
        else:
            challenger_f1 = float(res["metrics"].get("drifted_val_f1", 0.0))
            challenger_auc = float(res["metrics"].get("drifted_val_roc_auc", 0.0))
            lift = round(challenger_f1 - champion_f1, 4)

            if challenger_f1 >= champion_f1 + MIN_F1_IMPROVEMENT:
                beats_champion = True
                feedback = (
                    f"SUCCESS! Challenger F1 ({challenger_f1:.4f}) beat Champion F1 ({champion_f1:.4f}) "
                    f"by +{lift:.4f} (threshold +{MIN_F1_IMPROVEMENT}). Ready for HITL approval."
                )
                _emit_log(config, f"[Evaluator] {feedback}")
            else:
                feedback = (
                    f"Challenger F1 ({challenger_f1:.4f}) did not beat Champion ({champion_f1:.4f}) by "
                    f"+{MIN_F1_IMPROVEMENT} (lift: {lift:+.4f}). Try a different model family, regularization, "
                    f"or interaction features between transaction_velocity_24h and foreign_tx_ratio."
                )
                _emit_log(config, f"[Evaluator]{feedback}")
 
        attempt_record = {
            "iteration": iteration,
            "model_family": plan["model_family"],
            "hypothesis": plan["hypothesis"],
            "feature_engineering": plan["feature_engineering_notes"],
            "sandbox_success": res["success"],
            "drifted_val_f1": challenger_f1,
            "drifted_val_roc_auc": challenger_auc,
            "mlflow_run_id": res["mlflow_run_id"],
            "model_path": res["model_path"],
            "critic_feedback": feedback,
        }
        history.append(attempt_record)

        if challenger_f1 is not None:
            if best_attempt is None or challenger_f1 > (best_attempt.get("drifted_val_f1") or 0.0):
                best_attempt = attempt_record

        updates: dict[str, Any] = {
            "experiment_history": history,
            "best_attempt": best_attempt,
            "challenger_beats_champion": beats_champion,
        }

        if not beats_champion and iteration >= state["max_iterations"]:
            updates["approval_status"] = "NO_IMPROVEMENT"
            updates["status_message"] = (
                f"Exhausted {state['max_iterations']} iterations without beating Champion F1 ({champion_f1:.4f})."
            )
            _emit_log(config, f"[Evaluator]  {updates['status_message']}")

        return updates

def route_after_evaluation(state:AgentState) ->str:
    """condition edge: promote to HITL gate, retry loop, or stop."""
    if state.get("challenger_beats_champion"):
        return "hitl_approval_gate"
    if state.get("iteration",0) < state.get("max_iteration",3):
        return END

def hitl_approval_gate_node(state:AgentState, config: RunnableConfig)-> dict[str,Any]:
    best = state["best_attempt"]
    _emit_log(config, "\n[Node 5: HITL Approval Gate] Pausing workflow in PostgreSQL for ml_approver review...")

    human_decision = interrupt({
        "message":"Challenger model beat production @chammpion human ml_approver sign-off required.",
        "champion_version": state["champion_version"],
        "champion_f1":state["champion_f1"],
        "challenger_f1":best["drifted_val_f1"],
        "challenger_roc_auc": best["drifted_val_roc_auc"],
        "f1_lift": round(best["drifted_val_f1"] - state["champion_f1"], 4),
        "model_family": best["model_family"],
        "hypothesis": best["hypothesis"],
        "mlflow_run_id": best["mlflow_run_id"],
    })

    approved = bool(human_decision.get("approved", False))
    approver = str(human_decision.get("approver", "unknown_approver"))

    if not approved:
        msg = f"Promotion REJECTED by {approver}. Keeping @champion v{state['champion_version']}."
        _emit_log(config, f"[HITL Gate] {msg}")
        return {
            "approval_status": "REJECTED",
            "approver": approver,
            "status_message": msg,
        }

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    model_path = Path(best["model_path"])
    loaded_model = joblib.load(model_path)

    with mlflow.start_run(run_id=best["mlflow_run_id"]):
        mlflow.set_tag("approved_by", approver)
        mlflow.sklearn.log_model(
            sk_model=loaded_model,
            artifact_path="promoted_model",
            registered_model_name=MODEL_REGISTRY_NAME,
        )

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}'")
    new_version = str(max(int(v.version) for v in versions))
    client.set_registered_model_alias(
        name=MODEL_REGISTRY_NAME,
        alias="champion",
        version=new_version,
    )

    msg = (
        f"Promotion APPROVED by {approver}! Model '{MODEL_REGISTRY_NAME}' v{new_version} "
        f"({best['model_family']}, F1={best['drifted_val_f1']:.4f}) is now @champion!"
    )
    _emit_log(config, f"[HITL Gate]  {msg}")

    return {
        "approval_status": "APPROVED",
        "approver": approver,
        "promoted_version": new_version,
        "status_message": msg,
    }


def build_agent_graph(checkpointer=None):
    """Compiles the cyclic LangGraph StateGraph with an optional PostgreSQL checkpointer."""
    builder = StateGraph(AgentState)

    builder.add_node("drift_diagnoser", drift_diagnoser_node)
    builder.add_node("experiment_planner", experiment_planner_node)
    builder.add_node("sandboxed_trainer", sandboxed_trainer_node)
    builder.add_node("evaluator_critic", evaluator_critic_node)
    builder.add_node("hitl_approval_gate", hitl_approval_gate_node)

    builder.add_edge(START, "drift_diagnoser")
    builder.add_edge("drift_diagnoser", "experiment_planner")
    builder.add_edge("experiment_planner", "sandboxed_trainer")
    builder.add_edge("sandboxed_trainer", "evaluator_critic")
    builder.add_conditional_edges(
        "evaluator_critic",
        route_after_evaluation,
        {
            "hitl_approval_gate": "hitl_approval_gate",
            "experiment_planner": "experiment_planner",
            END: END,
        },
    )
    builder.add_edge("hitl_approval_gate", END)

    return builder.compile(checkpointer=checkpointer)
