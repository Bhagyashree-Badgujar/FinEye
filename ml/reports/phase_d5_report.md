# FinEye — Phase D5: Feature Refinement & Bridge Experiments Report

**Date:** 2026-11-10 18:16:43
**Scope:** `E:\FinEye\ml\`

## 1. Executive Summary

Phase D5 implements and benchmarks **Contract B+** (25 features: 10 backend features + 15 merchant categories).
Because FinEye's backend database schema already contains `Transaction.merchant_category`, this feature expansion requires zero changes to the backend schema while unlocking substantial predictive power.

## 2. Bridge Model Performance (Contract B+, 25 Features)

| Model | Val PR-AUC | Val ROC-AUC | Best F1 | Best Th | Prec / Rec | Alerts | Latency (ms/1k) |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.7815 | 0.9949 | 0.7212 | 0.95 | 0.6802 / 0.7675 | 1354 | 0.05 |
| **Random Forest** | 0.8388 | 0.9952 | 0.7688 | 0.80 | 0.8679 / 0.6900 | 954 | 3.11 |
| **XGBoost** | **0.8584** | **0.9959** | **0.7768** | **0.90** | 0.8269 / 0.7325 | 1063 | 2.16 |

## 3. Comparison Across All Contracts (XGBoost)

| Contract | Features | PR-AUC | ROC-AUC | Optimal F1 | Feasibility in FinEye Backend |
|---|---|---|---|---|---|
| **Contract A (Benchmark)** | 93 | 0.9427 | 0.9989 | 0.8734 | Requires 93 synthetic features |
| **Contract B+ (Bridge)** | 25 | **0.8584** | **0.9959** | **0.7768** | **Production-Ready: Fully Aligned** |
| **Contract B (Base Aligned)**| 10 | 0.7853 | 0.9834 | 0.7326 | Production-Ready: Fully Aligned |
