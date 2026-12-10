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

MIN_FI_IMPROVEMENT = 0.02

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