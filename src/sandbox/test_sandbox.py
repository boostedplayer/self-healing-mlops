"""
executed a samplexgboost training script and streams live log.
verifies read only dataset tampering are blocked.
"""

from src.sandbox.executor import run_in_sandbox

SAMPLE_TRAIN_SCRIPT = """
import json
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, roc_auc_score
print("sandbox loading drifted trining & validation datasets.")
train_df =pd.read_csv("/workspace/data/production_drifted_train.csv")
val_df = pd.read_csv("/workspace/data/production_drifted_val.csv")

target = "is_high_risk"
features = [c for c in train_df.columns if c != target]

x_train,y_train = train_df[features],train_df[target]
x_val,y_val = val_df[features],val_df[target]

print("[sandbox] training xgboost challenger model...")
model = XGBClassifier(
    n_estimators=40,
    max_depth=4,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42)


model.fit(
x_train,y_train,eval_set=[(x_val,y_val)],verbose=10)

preds = model.predict(x_val)
probs = model.predict_proba(x_val)[:,1]

metrics ={
    "drifted_val_f1":round(float(f1_score(y_val,preds)),4),
    "drifted_val_roc_auc": round(float(roc_auc_score(y_val, probs)), 4),
}
print(f"[Sandbox] Finished! Validation Metrics: {metrics}")

with open("/workspace/output/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
joblib.dump(model, "/workspace/output/model.joblib")
"""

SECURITY_TEST_SCRIPT = """
import urllib.request

# Attack 1: Try to exfiltrate data over the internet
try:
    urllib.request.urlopen("https://example.com", timeout=3)
    print("FAIL: Network access was NOT blocked!")
    raise SystemExit(1)
except Exception as e:
    print(f"PASS: Network blocked as expected -> {type(e).__name__}")

# Attack 2: Try to overwrite the read-only dataset
try:
    with open("/workspace/data/reference_train.csv", "a") as f:
        f.write("CORRUPTED")
    print("FAIL: Read-only data mount was NOT protected!")
    raise SystemExit(1)
except Exception as e:
    print(f"PASS: Read-only data mount protected -> {type(e).__name__}")

import json
with open("/workspace/output/metrics.json", "w") as f:
    json.dump({"security_checks_passed": True}, f)
"""

def main() -> None:
    print("\n=== TEST 1: Running XGBoost Training Inside Ephemeral Sandbox ===")
    res1 = run_in_sandbox(
        training_code=SAMPLE_TRAIN_SCRIPT,
        log_callback=lambda line: print(f"  | {line}"),
    )
    print(f"Success: {res1.success} | Duration: {res1.duration_sec}s | Metrics: {res1.metrics}")
    print(f"Saved Model Artifact: {res1.model_path}\n")

    print("=== TEST 2: Verifying Air-Gap Security (--network none & :ro mounts) ===")
    res2 = run_in_sandbox(
        training_code=SECURITY_TEST_SCRIPT,
        log_callback=lambda line: print(f"  | {line}"),
    )
    print(f"Security Test Success: {res2.success} | Result: {res2.metrics}\n")


if __name__ == "__main__":
    main()
