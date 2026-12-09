import os
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,roc_auc_score,precision_score,recall_score
from dotenv import load_dotenv
from src.baseline.generate_data import DATA_DIR,FEATURES,TARGET

load_dotenv()

EXPERIMENT_NAME = "self_healing_credit_risk"
MODEL_REGISTRY_NAME = "credit_risk_model"

def train_and_register_champion()->None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    ref_train = pd.read_csv(DATA_DIR/"reference_train.csv")
    ref_val = pd.read_csv(DATA_DIR/"reference_val.csv")
    prod_val = pd.read_csv(DATA_DIR/"production_drifted_val.csv")

    x_train,y_train = ref_train[FEATURES],ref_train[TARGET]
    x_ref_val,y_ref_val = ref_val[FEATURES],ref_val[TARGET]
    x_prod_val,y_prod_val = prod_val[FEATURES],prod_val[TARGET]

    pipe = Pipeline([
        ("scaler",StandardScaler()),("clf",LogisticRegression(C=0.5,max_iter=500,random_state=42))
    ])

    with mlflow.start_run(run_name="baseline_champion_v1") as run:
        pipe.fit(x_train,y_train)

        ref_preds = pipe.predict(x_ref_val)
        ref_probs = pipe.predict_proba(x_ref_val)[:,1]
        baseline_f1 = f1_score(y_ref_val,ref_preds)
        baseline_auc = roc_auc_score(y_ref_val,ref_probs)

        prod_preds = pipe.predict(x_prod_val)
        prod_probs = pipe.predict_proba(x_prod_val)[:,1]
        drifted_f1 = f1_score(y_prod_val,prod_preds)
        drifted_auc = roc_auc_score(y_prod_val,prod_probs)

        params ={
            "model_family":"LogisticRegression",
            "C":0.5,
            "training_dataset":"reference_train.csv"
        }

        metrics = {
            "baseline_val_f1": round(baseline_f1, 4),
            "baseline_val_roc_auc": round(baseline_auc, 4),
            "drifted_val_f1": round(drifted_f1, 4),
            "drifted_val_roc_auc": round(drifted_auc, 4),
            "drifted_val_precision": round(precision_score(y_prod_val, prod_preds), 4),
            "drifted_val_recall": round(recall_score(y_prod_val, prod_preds), 4),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=pipe,
            artifact_path="model",
            registered_model_name=MODEL_REGISTRY_NAME,
            input_example=x_train.iloc[:3],
        )

        client = MlflowClient()
        latest_versions = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}'")
        newest_version = max(int(v.version) for v in latest_versions)
        client.set_registered_model_alias(
            name=MODEL_REGISTRY_NAME,
            alias="champion",
            version=str(newest_version)
        )

        print("🏆 Baseline Champion Model Trained & Registered!")
        print(f"  - MLflow Run ID       : {run.info.run_id}")
        print(f"  - Registered Model    : {MODEL_REGISTRY_NAME} (v{newest_version} -> @champion)")
        print(f"  - Baseline Val F1     : {baseline_f1:.4f} (Healthy before drift)")
        print(f"  - Drifted Prod Val F1 : {drifted_f1:.4f} (⚠️ Severe degradation under drift!)")

if __name__ == "__main__":
    train_and_register_champion()