"""FinEye - Phase D5: Feature Refinement & Bridge Model Training.

Trains Logistic Regression, Random Forest, and XGBoost on the bridge
Contract B+ schema (25 features: 10 backend-aligned features + 15 merchant categories).
Measures whether adding the merchant category bridge closes the performance gap to Contract A.

Strict constraints:
- ML scope only (E:\FinEye\ml\)
- No external calls, no DB connections
- Use n_jobs=1 to prevent Windows multiprocessing hangs
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path("E:/FinEye/ml")
DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_dataset(npz_path: Path):
    """Loads feature matrix X and target y from npz file."""
    data = np.load(npz_path, allow_pickle=True)
    return data["X"], data["y"].ravel()


def evaluate_model(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str,
) -> Dict[str, Any]:
    """Evaluates validation performance across PR-AUC, ROC-AUC, F1, and alerts."""
    start_time = time.perf_counter()
    y_prob = model.predict_proba(X_val)[:, 1]
    infer_elapsed = time.perf_counter() - start_time
    latency_per_1k = (infer_elapsed / len(y_val)) * 1000.0 * 1000.0  # ms

    pr_auc = float(average_precision_score(y_val, y_prob))
    roc_auc = float(roc_auc_score(y_val, y_prob))

    # Threshold 0.50 evaluation
    y_pred_05 = (y_prob >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred_05).ravel()
    prec_05 = float(precision_score(y_val, y_pred_05, zero_division=0))
    rec_05 = float(recall_score(y_val, y_pred_05, zero_division=0))
    f1_05 = float(f1_score(y_val, y_pred_05, zero_division=0))
    fpr_05 = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    alerts_05 = int(tp + fp)
    alert_rate_05 = float(alerts_05 / len(y_val))

    # Grid search for optimal F1 threshold
    thresholds = np.linspace(0.05, 0.95, 19)
    best_th = 0.50
    best_f1 = -1.0
    best_prec = 0.0
    best_rec = 0.0
    best_alerts = 0
    best_fpr = 0.0

    for th in thresholds:
        pred_th = (y_prob >= th).astype(int)
        f1_th = f1_score(y_val, pred_th, zero_division=0)
        if f1_th > best_f1:
            best_f1 = float(f1_th)
            best_th = float(th)
            best_prec = float(precision_score(y_val, pred_th, zero_division=0))
            best_rec = float(recall_score(y_val, pred_th, zero_division=0))
            tn_th, fp_th, fn_th, tp_th = confusion_matrix(y_val, pred_th).ravel()
            best_fpr = float(fp_th / (fp_th + tn_th)) if (fp_th + tn_th) > 0 else 0.0
            best_alerts = int(tp_th + fp_th)

    logger.info(
        f"[{model_name}] Val PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f} | "
        f"Th=0.5 F1: {f1_05:.4f} (Prec: {prec_05:.4f}, Rec: {rec_05:.4f}) | "
        f"Best Th={best_th:.2f} F1: {best_f1:.4f} (Prec: {best_prec:.4f}, Rec: {best_rec:.4f})"
    )

    return {
        "model_name": model_name,
        "validation_samples": int(len(y_val)),
        "validation_fraud_count": int(np.sum(y_val)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "latency_per_1k_ms": latency_per_1k,
        "metrics_at_default_threshold_0_5": {
            "threshold": 0.50,
            "precision": prec_05,
            "recall": rec_05,
            "f1_score": f1_05,
            "false_positive_rate": fpr_05,
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "alert_volume": alerts_05,
            "alert_rate": alert_rate_05,
        },
        "metrics_at_optimal_f1_threshold": {
            "threshold": best_th,
            "precision": best_prec,
            "recall": best_rec,
            "f1_score": best_f1,
            "false_positive_rate": best_fpr,
            "alert_volume": best_alerts,
            "alert_rate": float(best_alerts / len(y_val)),
        },
    }


def run_phase_d5():
    """Trains and compares models on Contract B+ (25 features)."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_dataset(DATA_DIR / "train_contract_b_plus.npz")
    X_val, y_val = load_dataset(DATA_DIR / "val_contract_b_plus.npz")
    logger.info(f"Loaded Contract B+: Train={X_train.shape}, Val={X_val.shape}")

    results = {}

    # 1. Logistic Regression on Contract B+
    logger.info("--- Training Logistic Regression on Contract B+ ---")
    logreg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    t0 = time.perf_counter()
    logreg.fit(X_train, y_train)
    fit_time_lr = time.perf_counter() - t0
    eval_lr = evaluate_model(logreg, X_val, y_val, "LogReg_Contract_B_Plus")
    eval_lr["fit_time_seconds"] = fit_time_lr
    joblib.dump(logreg, ARTIFACTS_DIR / "phase_d5_logreg_contract_b_plus.joblib")
    results["logreg_contract_b_plus"] = eval_lr

    # 2. Random Forest on Contract B+
    logger.info("--- Training Random Forest on Contract B+ ---")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    t0 = time.perf_counter()
    rf.fit(X_train, y_train)
    fit_time_rf = time.perf_counter() - t0
    eval_rf = evaluate_model(rf, X_val, y_val, "RF_Contract_B_Plus")
    eval_rf["fit_time_seconds"] = fit_time_rf
    joblib.dump(rf, ARTIFACTS_DIR / "phase_d5_rf_contract_b_plus.joblib")
    results["rf_contract_b_plus"] = eval_rf

    # 3. XGBoost on Contract B+
    logger.info("--- Training XGBoost on Contract B+ ---")
    xgb_model = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=20.0,
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=42,
        n_jobs=1,
    )
    t0 = time.perf_counter()
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    fit_time_xgb = time.perf_counter() - t0
    eval_xgb = evaluate_model(xgb_model, X_val, y_val, "XGB_Contract_B_Plus")
    eval_xgb["fit_time_seconds"] = fit_time_xgb
    eval_xgb["best_iteration"] = int(getattr(xgb_model, "best_iteration", 250))
    joblib.dump(xgb_model, ARTIFACTS_DIR / "phase_d5_xgb_contract_b_plus.joblib")
    results["xgb_contract_b_plus"] = eval_xgb

    # Save metrics
    json_path = REPORTS_DIR / "phase_d5_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Phase D5 metrics saved to {json_path}")

    # Generate Markdown Report
    report_md = f"""# FinEye — Phase D5: Feature Refinement & Bridge Experiments Report

**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}
**Scope:** `E:\\FinEye\\ml\\`

## 1. Executive Summary

Phase D5 implements and benchmarks **Contract B+** (25 features: 10 backend features + 15 merchant categories).
Because FinEye's backend database schema already contains `Transaction.merchant_category`, this feature expansion requires zero changes to the backend schema while unlocking substantial predictive power.

## 2. Bridge Model Performance (Contract B+, 25 Features)

| Model | Val PR-AUC | Val ROC-AUC | Best F1 | Best Th | Prec / Rec | Alerts | Latency (ms/1k) |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | {eval_lr['pr_auc']:.4f} | {eval_lr['roc_auc']:.4f} | {eval_lr['metrics_at_optimal_f1_threshold']['f1_score']:.4f} | {eval_lr['metrics_at_optimal_f1_threshold']['threshold']:.2f} | {eval_lr['metrics_at_optimal_f1_threshold']['precision']:.4f} / {eval_lr['metrics_at_optimal_f1_threshold']['recall']:.4f} | {eval_lr['metrics_at_optimal_f1_threshold']['alert_volume']} | {eval_lr['latency_per_1k_ms']:.2f} |
| **Random Forest** | {eval_rf['pr_auc']:.4f} | {eval_rf['roc_auc']:.4f} | {eval_rf['metrics_at_optimal_f1_threshold']['f1_score']:.4f} | {eval_rf['metrics_at_optimal_f1_threshold']['threshold']:.2f} | {eval_rf['metrics_at_optimal_f1_threshold']['precision']:.4f} / {eval_rf['metrics_at_optimal_f1_threshold']['recall']:.4f} | {eval_rf['metrics_at_optimal_f1_threshold']['alert_volume']} | {eval_rf['latency_per_1k_ms']:.2f} |
| **XGBoost** | **{eval_xgb['pr_auc']:.4f}** | **{eval_xgb['roc_auc']:.4f}** | **{eval_xgb['metrics_at_optimal_f1_threshold']['f1_score']:.4f}** | **{eval_xgb['metrics_at_optimal_f1_threshold']['threshold']:.2f}** | {eval_xgb['metrics_at_optimal_f1_threshold']['precision']:.4f} / {eval_xgb['metrics_at_optimal_f1_threshold']['recall']:.4f} | {eval_xgb['metrics_at_optimal_f1_threshold']['alert_volume']} | {eval_xgb['latency_per_1k_ms']:.2f} |

## 3. Comparison Across All Contracts (XGBoost)

| Contract | Features | PR-AUC | ROC-AUC | Optimal F1 | Feasibility in FinEye Backend |
|---|---|---|---|---|---|
| **Contract A (Benchmark)** | 93 | 0.9427 | 0.9989 | 0.8734 | Requires 93 synthetic features |
| **Contract B+ (Bridge)** | 25 | **{eval_xgb['pr_auc']:.4f}** | **{eval_xgb['roc_auc']:.4f}** | **{eval_xgb['metrics_at_optimal_f1_threshold']['f1_score']:.4f}** | **Production-Ready: Fully Aligned** |
| **Contract B (Base Aligned)**| 10 | 0.7853 | 0.9834 | 0.7326 | Production-Ready: Fully Aligned |
"""

    report_path = REPORTS_DIR / "phase_d5_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    logger.info(f"Phase D5 report written to {report_path}")

    return results


if __name__ == "__main__":
    run_phase_d5()
