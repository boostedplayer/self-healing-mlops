"""
contains langgraph state schema and pydantic structure outputs
for the autonomous mlops and self healing ml pipeline agent.

"""
from typing import Any, Literal,TypedDict
from pydantic import BaseModel,Field

class DriftDiagnosis(BaseModel):
    """will give structure output from the drift diagnoser node"""
    summary: str = Field(
        description="concise technical explanation of what shifted and why the champion degraded"
    )
    likely_stale_features: list[str] = Field(
        description="features that apprear noisy, degraded, or unreliable under the new regime"

    )
    high_signal_features:list[str] = Field(
        description="features or feature interactions that should be prioritized in retraining"
    )
    recommended_strategy: str = Field(
        description="high level modeling strategy (e.g., tree ensembles, interaction features)"
    )

class ExperimentPlan(BaseModel):
    """will give structure output from the eperiment planner node"""
    hypothesis: str = Field(
        description="Clear scientific hypothesis for this interation (why it should beat champion and prior attempts)."
    )

    model_family: Literal['XGBoost','LightGBM','RandomForest','GradientBoosting']=Field(
        description="classical ML model family to train."
    )

    feature_engineering_notes: str = Field(
        description="summary of feature transformation, interactions, or dropped features."
    )

    training_code:str=Field(
        description="Complete, runnable, self-contained Python script (NO markdown backticks) "
            "that reads /workspace/data/production_drifted_train.csv and "
            "/workspace/data/production_drifted_val.csv, trains the model, prints epoch/progress logs, "
            "and writes /workspace/output/metrics.json and /workspace/output/model.joblib."
    )

class AgentState(TypedDict, total=False):
    """Full persistent state stored in postgresSQL by Langgraph AsynPostgresSaver"""

    drift_reports: dict[str,Any]
    champion_f1: float
    champion_version: str

    diagnosis: dict[str,Any]

    iteration: int
    max_iteration: int
    current_plan: dict[str,Any]
    last_sandbox_resut: dict[str,Any]
    experiment_history:list[dict[str,Any]]
    best_attempt:dict[str,Any] | None
    challenger_beats_champion:bool

    approval_status:str 
    approver: str | None
    promoted_version: str | None
    status_message: str
