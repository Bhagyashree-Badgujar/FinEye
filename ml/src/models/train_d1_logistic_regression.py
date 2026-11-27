"""
Phase D1: Logistic Regression Baseline Training & Evaluation.

Trains Logistic Regression baseline models independently on:
- Contract A (Full BankSim Research: 93 features)
- Contract B (Backend-Aligned Experimental Proxy: 10 features)

Evaluates on the chronological validation split (steps 120-149) only.
Test set (steps 150-179) remains sealed.
"""
from pathlib import Path
import json
import time
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_model(model, X_val, y_val, model_name, contract_name, feature_names):
    t_pred_start = time.perf_counter()
    y_prob = model.predict_proba(X_val)[:, 1]
    pred_time = time.perf_counter() - t_pred_start

    # Metrics computation
    pr_auc = float(average_precision_score(y_val, y_prob))
    roc_auc = float(roc_auc_score(y_val, y_prob))

    # Single-sample inference latency benchmark (1,000 samples)
    sample_indices = np.random.choice(len(X_val), size=1000, replace=False)
    single_times = []
    for idx in sample_indices:
        x_single = X_val[idx : idx + 1]
        t0 = time.perf_counter()
        _ = model.predict_proba(x_single)
        single_times.append(time.perf_counter() - t0)
    avg_latency_us = float(np.mean(single_times) * 1e6)

    threshold_results = {}
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        cm = confusion_matrix(y_val, y_pred)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        prec = float(precision_score(y_val, y_pred, zero_division=0))
        rec = float(recall_score(y_val, y_pred, zero_division=0))
        f1 = float(f1_score(y_val, y_pred, zero_division=0))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        alerts = int(tp + fp)
        alert_rate = float(alerts / len(y_val) * 100)

        threshold_results[str(th)] = {
            "threshold": th,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "false_positive_rate": fpr,
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "total_alerts": alerts,
            "alert_rate_pct": alert_rate,
        }

    default_res = threshold_results["0.5"]

    return {
        "model_name": model_name,
        "contract": contract_name,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "default_metrics_th_0_5": default_res,
        "threshold_analysis": threshold_results,
        "prediction_time_seconds_full_val": pred_time,
        "single_sample_latency_microseconds": avg_latency_us,
    }


def main():
    processed_dir = Path("ml/data/processed")
    models_dir = Path("ml/artifacts/models")
    reports_dir = Path("ml/reports")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("PHASE D1: LOGISTIC REGRESSION BASELINE TRAINING & COMPARISON")
    print("=================================================================")

    # -------------------------------------------------------------
    # 1. CONTRACT A: Full BankSim (93 features)
    # -------------------------------------------------------------
    print("\n--- Training Model A: Contract A (Full BankSim: 93 Features) ---")
    data_a_train = np.load(processed_dir / "train_processed.npz")
    data_a_val = np.load(processed_dir / "val_processed.npz")

    X_train_a, y_train_a = data_a_train["X"], data_a_train["y"]
    X_val_a, y_val_a = data_a_val["X"], data_a_val["y"]

    with open(processed_dir / "data_preparation_metadata.json", "r") as f:
        meta_a = json.load(f)
    feature_names_a = meta_a["feature_names"]

    print(f"X_train_a shape: {X_train_a.shape}, fraud: {y_train_a.sum():,} ({y_train_a.mean()*100:.4f}%)")
    print(f"X_val_a shape:   {X_val_a.shape}, fraud: {y_val_a.sum():,} ({y_val_a.mean()*100:.4f}%)")

    model_a = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
        C=1.0,
    )

    t0 = time.perf_counter()
    model_a.fit(X_train_a, y_train_a)
    train_time_a = time.perf_counter() - t0
    print(f"Model A fitted in {train_time_a:.2f} seconds.")

    eval_a = evaluate_model(
        model=model_a,
        X_val=X_val_a,
        y_val=y_val_a,
        model_name="LogisticRegression_Baseline_ContractA",
        contract_name="Contract A (Full BankSim: 93 Features)",
        feature_names=feature_names_a,
    )
    eval_a["training_time_seconds"] = train_time_a
    eval_a["hyperparameters"] = {
        "class_weight": "balanced",
        "max_iter": 1000,
        "solver": "lbfgs",
        "random_state": 42,
        "C": 1.0,
    }

    # Save Model A
    model_a_path = models_dir / "phase_d1_logreg_contract_a.joblib"
    joblib.dump(model_a, model_a_path)
    print(f"Model A artifact saved to {model_a_path}")
    print(f"Model A Validation PR-AUC: {eval_a['pr_auc']:.4f}, ROC-AUC: {eval_a['roc_auc']:.4f}")
    print(f"Model A (th=0.5): Precision={eval_a['default_metrics_th_0_5']['precision']:.4f}, "
          f"Recall={eval_a['default_metrics_th_0_5']['recall']:.4f}, "
          f"F1={eval_a['default_metrics_th_0_5']['f1_score']:.4f}, "
          f"FPR={eval_a['default_metrics_th_0_5']['false_positive_rate']:.4f}, "
          f"Alerts={eval_a['default_metrics_th_0_5']['total_alerts']} ({eval_a['default_metrics_th_0_5']['alert_rate_pct']:.2f}%)")

    # -------------------------------------------------------------
    # 2. CONTRACT B: Backend-Aligned Experimental Proxy (10 features)
    # -------------------------------------------------------------
    print("\n--- Training Model B: Contract B (Backend-Aligned Proxy: 10 Features) ---")
    data_b_train = np.load(processed_dir / "train_contract_b.npz")
    data_b_val = np.load(processed_dir / "val_contract_b.npz")

    X_train_b, y_train_b = data_b_train["X"], data_b_train["y"]
    X_val_b, y_val_b = data_b_val["X"], data_b_val["y"]

    with open(processed_dir / "contract_b_metadata.json", "r") as f:
        meta_b = json.load(f)
    feature_names_b = meta_b["feature_order"]

    print(f"X_train_b shape: {X_train_b.shape}, fraud: {y_train_b.sum():,} ({y_train_b.mean()*100:.4f}%)")
    print(f"X_val_b shape:   {X_val_b.shape}, fraud: {y_val_b.sum():,} ({y_val_b.mean()*100:.4f}%)")

    model_b = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
        C=1.0,
    )

    t0 = time.perf_counter()
    model_b.fit(X_train_b, y_train_b)
    train_time_b = time.perf_counter() - t0
    print(f"Model B fitted in {train_time_b:.2f} seconds.")

    eval_b = evaluate_model(
        model=model_b,
        X_val=X_val_b,
        y_val=y_val_b,
        model_name="LogisticRegression_Baseline_ContractB",
        contract_name="Contract B (Backend-Aligned Experimental: 10 Features)",
        feature_names=feature_names_b,
    )
    eval_b["training_time_seconds"] = train_time_b
    eval_b["hyperparameters"] = {
        "class_weight": "balanced",
        "max_iter": 1000,
        "solver": "lbfgs",
        "random_state": 42,
        "C": 1.0,
    }

    # Save Model B
    model_b_path = models_dir / "phase_d1_logreg_contract_b.joblib"
    joblib.dump(model_b, model_b_path)
    print(f"Model B artifact saved to {model_b_path}")
    print(f"Model B Validation PR-AUC: {eval_b['pr_auc']:.4f}, ROC-AUC: {eval_b['roc_auc']:.4f}")
    print(f"Model B (th=0.5): Precision={eval_b['default_metrics_th_0_5']['precision']:.4f}, "
          f"Recall={eval_b['default_metrics_th_0_5']['recall']:.4f}, "
          f"F1={eval_b['default_metrics_th_0_5']['f1_score']:.4f}, "
          f"FPR={eval_b['default_metrics_th_0_5']['false_positive_rate']:.4f}, "
          f"Alerts={eval_b['default_metrics_th_0_5']['total_alerts']} ({eval_b['default_metrics_th_0_5']['alert_rate_pct']:.2f}%)")

    # -------------------------------------------------------------
    # 3. Save Summary Metrics JSON
    # -------------------------------------------------------------
    metrics_summary = {
        "phase": "D1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_a_contract_a": eval_a,
        "model_b_contract_b": eval_b,
    }
    metrics_path = reports_dir / "phase_d1_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"\nAll Phase D1 metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
