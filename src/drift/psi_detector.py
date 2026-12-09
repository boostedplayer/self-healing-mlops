"""
population stability index(psi) drift monitoring engine
compares refrence training distribuition against incoming production logs
"""

import json
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from src.baseline.generate_data import DATA_DIR,FEATURES

PSI_MODERATE_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
DRIFT_REPORT_PATH = DATA_DIR/"latest_drift_report.json"


def compute_feature_psi(reference:np.ndarray,current:np.ndarray,n_bins:int=10,eps:float=1e-4)->float:
    """
    Computes Population Stability Index (PSI) for a single numerical feature
    using fixed reference quantile bin edges.
    """
    quantiles = np.linspace(0,1,n_bins+1)
    bin_edges = np.unique(np.quantile(reference,quantiles))

    bin_edges[0]=-np.inf
    bin_edges[-1]=np.inf

    ref_counts, _ = np.histogram(reference,bins=bin_edges)
    cur_counts, _ = np.histogram(current,bins=bin_edges)
    ref_props = np.clip(ref_counts / max(len(reference), 1), eps, None)
    cur_props = np.clip(cur_counts / max(len(current), 1), eps, None)

    psi_value = np.sum((ref_props - cur_props) * np.log(ref_props / cur_props))
    return float(round(psi_value, 4))

def classify_psi_severity(psi:float)->str:
    if psi >= PSI_CRITICAL_THRESHOLD:
        return "CRITICAL"
    if psi >= PSI_MODERATE_THRESHOLD:
        return "MODERATE"
    return "STABLE"

def run_drift_scan(
        reference_csv: Path = DATA_DIR/"reference_train.csv",
        production_csv: Path = DATA_DIR/"production_drifted_val.csv",
    )-> dict[str,Any]:
    """
    Scans all model features for distribution drift and writes a structured report
    for the LangGraph Drift Diagnoser node.
    """
    ref_df = pd.read_csv(reference_csv)
    prod_df = pd.read_csv(production_csv)

    feature_reports: dict[str,dict[str.Any]] = {}
    drifted_features: list[str]=[]

    for col in FEATURES:
        ref_vals = ref_df[col].dropna().to_numpy()
        prod_vals = prod_df[col].dropna().to_numpy()

        psi_score = compute_feature_psi(ref_vals,prod_vals)
        severity = classify_psi_severity(psi_score)
        ref_mean, prod_mean = float(ref_vals.mean()), float(prod_vals.mean())
        mean_shift_pct = ((prod_mean - ref_mean) / (abs(ref_mean) + 1e-6)) * 100.0

        feature_reports[col] = {
            "psi": psi_score,
            "severity": severity,
            "ref_mean": round(ref_mean, 4),
            "prod_mean": round(prod_mean, 4),
            "ref_std": round(float(ref_vals.std()), 4),
            "prod_std": round(float(prod_vals.std()), 4),
            "mean_shift_pct": round(mean_shift_pct, 2),
        }

        if severity == "CRITICAL":
            drifted_features.append(col)

    max_psi = max(info["psi"] for info in feature_reports.values())
    trigger_retraining = len(drifted_features) > 0

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reference_source": str(reference_csv),
        "production_source": str(production_csv),
        "psi_critical_threshold": PSI_CRITICAL_THRESHOLD,
        "max_psi": max_psi,
        "drifted_features": drifted_features,
        "trigger_retraining": trigger_retraining,
        "feature_breakdown": feature_reports,
    }

    DRIFT_REPORT_PATH.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    report = run_drift_scan()
    print("\n🔍 PSI Data Drift Scan Report")
    print("=" * 68)
    print(f"{'Feature':<28} | {'PSI':<8} | {'Severity':<10} | {'Mean Shift'}")
    print("-" * 68)
    for feat, stats in report["feature_breakdown"].items():
        flag = "🚨" if stats["severity"] == "CRITICAL" else "✅"
        print(
            f"{feat:<28} | {stats['psi']:<8.4f} | "
            f"{flag} {stats['severity']:<7} | {stats['mean_shift_pct']:+.1f}%"
        )
    print("=" * 68)
    print(f"Critically Drifted Features : {report['drifted_features']}")
    print(f"Trigger LangGraph Pipeline? : {report['trigger_retraining']}")
    print(f"Saved JSON report to        : {DRIFT_REPORT_PATH}\n")


if __name__ == "__main__":
    main()


    
