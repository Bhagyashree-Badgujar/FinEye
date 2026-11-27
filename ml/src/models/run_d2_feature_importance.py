"""
Phase D2: Feature Importance, Permutation Importance, and Feature Ablation.

Analyzes:
1. Model coefficients and odds ratios for Contract A (93 features) and Contract B (10 features).
2. Permutation importance on the chronological validation split (PR-AUC drop).
3. Grouped feature ablation experiments to isolate the value of:
   - Transaction amounts & deviations
   - Customer velocity & history
   - Counterparty graph features
   - Merchant categories (15 categories)
   - Synthetic merchant identities (50 IDs)
   - Demographics (age & gender)
   - Bridging candidate: Contract B (10 features) + Merchant Category (15 categories) = 25 features.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score


def analyze_model_coefficients(model, feature_names):
    coefs = model.coef_[0]
    intercept = float(model.intercept_[0])
    records = []
    for name, c in zip(feature_names, coefs):
        records.append({
            "feature": name,
            "coefficient": float(c),
            "abs_coefficient": float(abs(c)),
            "odds_ratio": float(np.exp(c)),
        })
    records.sort(key=lambda x: x["abs_coefficient"], reverse=True)
    return {
        "intercept": intercept,
        "features": records,
        "top_positive_risk_drivers": [r for r in records if r["coefficient"] > 0][:15],
        "top_negative_risk_drivers": [r for r in records if r["coefficient"] < 0][:15],
    }


def compute_permutation_importance(model, X_val, y_val, feature_names, n_samples=5000, n_repeats=3):
    # Sample a representative subset of validation data for efficient permutation
    np.random.seed(42)
    if len(X_val) > n_samples:
        indices = np.random.choice(len(X_val), size=n_samples, replace=False)
        X_sub = X_val[indices]
        y_sub = y_val[indices]
    else:
        X_sub = X_val
        y_sub = y_val

    base_pr_auc = float(average_precision_score(y_sub, model.predict_proba(X_sub)[:, 1]))

    perm_res = permutation_importance(
        model,
        X_sub,
        y_sub,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=1,
    )

    results = []
    for i, name in enumerate(feature_names):
        results.append({
            "feature": name,
            "importance_mean": float(perm_res.importances_mean[i]),
            "importance_std": float(perm_res.importances_std[i]),
        })
    results.sort(key=lambda x: x["importance_mean"], reverse=True)
    return {
        "baseline_subsample_pr_auc": base_pr_auc,
        "features": results,
        "top_important_features": results[:15],
    }


def run_ablation_experiments(X_train_a, y_train_a, X_val_a, y_val_a, feature_names_a):
    """
    Evaluates model performance when specific feature families are ablated (removed),
    and evaluates a 'Contract B + Merchant Category' bridge candidate.
    """
    # Group indices
    groups = {
        "amount_and_deviation": [
            i for i, f in enumerate(feature_names_a)
            if f.startswith("num__amount") or f.startswith("num__log_amount")
            or "deviation" in f
        ],
        "customer_velocity_and_history": [
            i for i, f in enumerate(feature_names_a)
            if "customer_tx_count" in f or "customer_amt_total" in f
            or "customer_tenure" in f or "customer_avg_amount" in f
        ],
        "counterparty_and_graph": [
            i for i, f in enumerate(feature_names_a)
            if "degree" in f or "merchant_tx_count" in f or "is_new_merchant" in f
        ],
        "merchant_category": [
            i for i, f in enumerate(feature_names_a) if f.startswith("cat__category_")
        ],
        "merchant_identity": [
            i for i, f in enumerate(feature_names_a) if f.startswith("cat__merchant_")
        ],
        "demographics": [
            i for i, f in enumerate(feature_names_a)
            if f.startswith("cat__age_cleaned_") or f.startswith("cat__gender_cleaned_")
        ],
    }

    ablation_results = {}

    def _train_and_eval(feature_indices, name, desc):
        X_tr = X_train_a[:, feature_indices]
        X_v = X_val_a[:, feature_indices]

        clf = LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42, C=1.0)
        t0 = time.perf_counter()
        clf.fit(X_tr, y_train_a)
        fit_t = time.perf_counter() - t0

        y_prob = clf.predict_proba(X_v)[:, 1]
        pr_auc = float(average_precision_score(y_val_a, y_prob))
        roc_auc = float(roc_auc_score(y_val_a, y_prob))

        ablation_results[name] = {
            "name": name,
            "description": desc,
            "feature_count": len(feature_indices),
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "fit_time_seconds": fit_t,
        }
        print(f"[{name:<35}] Feats: {len(feature_indices):<2} | PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")

    all_indices = list(range(len(feature_names_a)))
    print("\n--- Running Ablation Experiments on Contract A ---")

    # 1. Full Model (Baseline)
    _train_and_eval(all_indices, "full_contract_a", "All 93 features")

    # 2. Ablate Merchant Identities (remove 50 synthetic IDs)
    no_merch = [i for i in all_indices if i not in groups["merchant_identity"]]
    _train_and_eval(no_merch, "ablate_merchant_identities", "Remove 50 synthetic merchant IDs (43 features left)")

    # 3. Ablate Demographics (remove age & gender)
    no_demo = [i for i in all_indices if i not in groups["demographics"]]
    _train_and_eval(no_demo, "ablate_demographics", "Remove 12 demographic features (81 features left)")

    # 4. Ablate Graph Features (remove counterparty degrees and merchant volume)
    no_graph = [i for i in all_indices if i not in groups["counterparty_and_graph"]]
    _train_and_eval(no_graph, "ablate_graph_features", "Remove 4 graph/counterparty features (89 features left)")

    # 5. Ablate Merchant Categories (remove 15 category columns)
    no_cat = [i for i in all_indices if i not in groups["merchant_category"]]
    _train_and_eval(no_cat, "ablate_merchant_category", "Remove 15 category columns (78 features left)")

    # 6. Ablate Customer Velocity & History
    no_vel = [i for i in all_indices if i not in groups["customer_velocity_and_history"]]
    _train_and_eval(no_vel, "ablate_customer_velocity", "Remove customer velocity/history (85 features left)")

    # 7. Core Production Bridge Candidate: Contract B (10 features) + Merchant Categories (15 features) = 25 features!
    # In Contract A, indices for Contract B equivalents:
    contract_b_indices = [
        feature_names_a.index("num__amount"),
        feature_names_a.index("num__log_amount"),
        feature_names_a.index("num__customer_tx_count_1step"),
        feature_names_a.index("num__customer_amt_total_1step"),
        feature_names_a.index("num__customer_tx_count_7step"),
        feature_names_a.index("num__customer_avg_amount_30step"),
        feature_names_a.index("num__amount_deviation_ratio"),
        feature_names_a.index("bin__is_amount_deviation_ratio_missing"),
        feature_names_a.index("bin__is_new_merchant"),
        feature_names_a.index("num__customer_tenure_steps"),
    ]
    bridge_indices = contract_b_indices + groups["merchant_category"]
    _train_and_eval(bridge_indices, "bridge_contract_b_plus_category", "Contract B (10 feats) + 15 Merchant Categories (25 features total)")

    return ablation_results


def main():
    processed_dir = Path("ml/data/processed")
    models_dir = Path("ml/artifacts/models")
    reports_dir = Path("ml/reports")

    print("=================================================================")
    print("PHASE D2: FEATURE IMPORTANCE, PERMUTATION IMPORTANCE & ABLATION")
    print("=================================================================")

    # Load models
    model_a = joblib.load(models_dir / "phase_d1_logreg_contract_a.joblib")
    model_b = joblib.load(models_dir / "phase_d1_logreg_contract_b.joblib")

    # Load data
    data_a_train = np.load(processed_dir / "train_processed.npz")
    data_a_val = np.load(processed_dir / "val_processed.npz")
    data_b_val = np.load(processed_dir / "val_contract_b.npz")

    X_train_a, y_train_a = data_a_train["X"], data_a_train["y"]
    X_val_a, y_val_a = data_a_val["X"], data_a_val["y"]
    X_val_b, y_val_b = data_b_val["X"], data_b_val["y"]

    with open(processed_dir / "data_preparation_metadata.json", "r") as f:
        meta_a = json.load(f)
    feature_names_a = meta_a["feature_names"]

    with open(processed_dir / "contract_b_metadata.json", "r") as f:
        meta_b = json.load(f)
    feature_names_b = meta_b["feature_order"]

    # 1. Model Coefficients
    print("\n[1] Analyzing Model Coefficients...")
    coefs_a = analyze_model_coefficients(model_a, feature_names_a)
    coefs_b = analyze_model_coefficients(model_b, feature_names_b)

    print("\n--- Model A Top 5 Positive Risk Drivers (Increase Fraud Odds) ---")
    for r in coefs_a["top_positive_risk_drivers"][:5]:
        print(f" * {r['feature']:<40} Coef: {r['coefficient']:+.4f} (Odds Ratio: {r['odds_ratio']:.2f}x)")

    print("\n--- Model A Top 5 Negative Risk Drivers (Decrease Fraud Odds) ---")
    for r in coefs_a["top_negative_risk_drivers"][:5]:
        print(f" * {r['feature']:<40} Coef: {r['coefficient']:+.4f} (Odds Ratio: {r['odds_ratio']:.2f}x)")

    print("\n--- Model B All 10 Coefficients ---")
    for r in coefs_b["features"]:
        print(f" * {r['feature']:<35} Coef: {r['coefficient']:+.4f} (Odds Ratio: {r['odds_ratio']:.2f}x)")

    # 2. Permutation Importance
    print("\n[2] Computing Permutation Importance on Validation Data (PR-AUC Drop)...")
    perm_a = compute_permutation_importance(model_a, X_val_a, y_val_a, feature_names_a, n_samples=15000)
    perm_b = compute_permutation_importance(model_b, X_val_b, y_val_b, feature_names_b, n_samples=15000)

    print("\n--- Model A Top 10 Permutation Importance (PR-AUC drop when shuffled) ---")
    for r in perm_a["top_important_features"][:10]:
        print(f" * {r['feature']:<40} Mean Drop: {r['importance_mean']:+.4f} (+/- {r['importance_std']:.4f})")

    print("\n--- Model B Permutation Importance ---")
    for r in perm_b["top_important_features"]:
        print(f" * {r['feature']:<35} Mean Drop: {r['importance_mean']:+.4f} (+/- {r['importance_std']:.4f})")

    # 3. Ablation Experiments
    print("\n[3] Running Feature Family Ablation Experiments...")
    ablation_res = run_ablation_experiments(X_train_a, y_train_a, X_val_a, y_val_a, feature_names_a)

    # Save Results
    d2_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "coefficients_contract_a": coefs_a,
        "coefficients_contract_b": coefs_b,
        "permutation_importance_contract_a": perm_a,
        "permutation_importance_contract_b": perm_b,
        "ablation_experiments": ablation_res,
    }
    out_path = reports_dir / "phase_d2_feature_importance.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(d2_results, f, indent=2)
    print(f"\nAll Phase D2 analysis saved to {out_path}")


if __name__ == "__main__":
    main()
