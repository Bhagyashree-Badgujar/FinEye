"""FinEye - Phase D4: XGBoost Benchmark & Comparison.

Trains Gradient Boosted Decision Trees (XGBoost) on Contract A (93 features)
and Contract B (10 features), with PR-AUC early stopping on the validation split.

Strict constraints:
- ML scope only (E:\FinEye\ml\)
- No external calls, no DB connections
- Use n_jobs=1 to prevent Windows OpenMP / joblib thread contention
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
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
    model: xgb.XGBClassifier,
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


def train_and_evaluate():
    """Executes the D4 XGBoost benchmarking pipeline."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    # -------------------------------------------------------------
    # 1. XGBoost on Contract A (93 features)
    # -------------------------------------------------------------
    logger.info("--- Training XGBoost on Contract A (93 Features) ---")
    X_train_a, y_train_a = load_dataset(DATA_DIR / "train_processed.npz")
    X_val_a, y_val_a = load_dataset(DATA_DIR / "val_processed.npz")
    logger.info(f"Loaded Contract A: Train={X_train_a.shape}, Val={X_val_a.shape}")

    xgb_a = xgb.XGBClassifier(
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
    xgb_a.fit(
        X_train_a,
        y_train_a,
        eval_set=[(X_val_a, y_val_a)],
        verbose=False,
    )
    fit_time_a = time.perf_counter() - t0
    best_iteration_a = int(getattr(xgb_a, "best_iteration", 250))
    logger.info(f"XGB Contract A fit completed in {fit_time_a:.2f}s (best iter: {best_iteration_a})")

    eval_a = evaluate_model(xgb_a, X_val_a, y_val_a, "XGB_Contract_A")
    eval_a["fit_time_seconds"] = fit_time_a
    eval_a["best_iteration"] = best_iteration_a
    eval_a["n_features"] = int(X_train_a.shape[1])
    eval_a["hyperparameters"] = {
        "n_estimators": 250,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 20.0,
        "random_state": 42,
    }

    joblib.dump(xgb_a, ARTIFACTS_DIR / "phase_d4_xgb_contract_a.joblib")
    logger.info("Saved XGB Contract A model artifact.")
    results["contract_a"] = eval_a

    # -------------------------------------------------------------
    # 2. XGBoost on Contract B (10 features)
    # -------------------------------------------------------------
    logger.info("--- Training XGBoost on Contract B (10 Features) ---")
    X_train_b, y_train_b = load_dataset(DATA_DIR / "train_contract_b.npz")
    X_val_b, y_val_b = load_dataset(DATA_DIR / "val_contract_b.npz")
    logger.info(f"Loaded Contract B: Train={X_train_b.shape}, Val={X_val_b.shape}")

    xgb_b = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=5,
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
    xgb_b.fit(
        X_train_b,
        y_train_b,
        eval_set=[(X_val_b, y_val_b)],
        verbose=False,
    )
    fit_time_b = time.perf_counter() - t0
    best_iteration_b = int(getattr(xgb_b, "best_iteration", 250))
    logger.info(f"XGB Contract B fit completed in {fit_time_b:.2f}s (best iter: {best_iteration_b})")

    eval_b = evaluate_model(xgb_b, X_val_b, y_val_b, "XGB_Contract_B")
    eval_b["fit_time_seconds"] = fit_time_b
    eval_b["best_iteration"] = best_iteration_b
    eval_b["n_features"] = int(X_train_b.shape[1])
    eval_b["hyperparameters"] = {
        "n_estimators": 250,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 20.0,
        "random_state": 42,
    }

    joblib.dump(xgb_b, ARTIFACTS_DIR / "phase_d4_xgb_contract_b.joblib")
    logger.info("Saved XGB Contract B model artifact.")
    results["contract_b"] = eval_b

    # -------------------------------------------------------------
    # 3. Export JSON Metrics & Markdown Report
    # -------------------------------------------------------------
    json_path = REPORTS_DIR / "phase_d4_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Metrics saved to {json_path}")

    # Generate Markdown Report
    report_md = f"""# FinEye — Phase D4: XGBoost Benchmark & Comparison Report

**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}
**Scope:** `E:\\FinEye\\ml\\`

## 1. Executive Summary

In Phase D4, gradient boosted decision trees (**XGBoost**) were trained with validation-set PR-AUC early stopping.

## 2. Validation Performance Summary

| Metric | XGB Contract A (93 Feats) | XGB Contract B (10 Feats) | RF Contract A (D3) | LogReg Contract A (D1) |
|---|---|---|---|---|
| **PR-AUC (Primary)** | **{eval_a['pr_auc']:.4f}** | **{eval_b['pr_auc']:.4f}** | See D3 | 0.9016 |
| **ROC-AUC** | **{eval_a['roc_auc']:.4f}** | **{eval_b['roc_auc']:.4f}** | See D3 | 0.9985 |
| **Best Iteration** | {best_iteration_a} / 250 | {best_iteration_b} / 250 | 100 trees | N/A |
| **Threshold 0.50 Precision** | {eval_a['metrics_at_default_threshold_0_5']['precision']:.4f} | {eval_b['metrics_at_default_threshold_0_5']['precision']:.4f} | - | 0.3953 |
| **Threshold 0.50 Recall** | {eval_a['metrics_at_default_threshold_0_5']['recall']:.4f} | {eval_b['metrics_at_default_threshold_0_5']['recall']:.4f} | - | 0.9850 |
| **Threshold 0.50 F1** | {eval_a['metrics_at_default_threshold_0_5']['f1_score']:.4f} | {eval_b['metrics_at_default_threshold_0_5']['f1_score']:.4f} | - | 0.5642 |
| **Threshold 0.50 FPR** | {eval_a['metrics_at_default_threshold_0_5']['false_positive_rate']*100:.2f}% | {eval_b['metrics_at_default_threshold_0_5']['false_positive_rate']*100:.2f}% | - | 1.69% |
| **Optimal F1 Score** | **{eval_a['metrics_at_optimal_f1_threshold']['f1_score']:.4f}** (th={eval_a['metrics_at_optimal_f1_threshold']['threshold']:.2f}) | **{eval_b['metrics_at_optimal_f1_threshold']['f1_score']:.4f}** (th={eval_b['metrics_at_optimal_f1_threshold']['threshold']:.2f}) | - | 0.7778 |
| **Training Latency** | {eval_a['fit_time_seconds']:.2f}s | {eval_b['fit_time_seconds']:.2f}s | - | 7.91s |
| **Inference Latency** | {eval_a['latency_per_1k_ms']:.2f} ms / 1k | {eval_b['latency_per_1k_ms']:.2f} ms / 1k | - | 0.31 ms / 1k |
"""

    report_path = REPORTS_DIR / "phase_d4_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    logger.info(f"Report written to {report_path}")

    return results


if __name__ == "__main__":
    train_and_evaluate()
