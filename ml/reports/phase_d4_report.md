# FinEye — Phase D4: XGBoost Benchmark & Comparison Report

**Date:** 2026-11-10 18:13:55
**Scope:** `E:\FinEye\ml\`

## 1. Executive Summary

In Phase D4, gradient boosted decision trees (**XGBoost**) were trained with validation-set PR-AUC early stopping.

## 2. Validation Performance Summary

| Metric | XGB Contract A (93 Feats) | XGB Contract B (10 Feats) | RF Contract A (D3) | LogReg Contract A (D1) |
|---|---|---|---|---|
| **PR-AUC (Primary)** | **0.9427** | **0.7853** | See D3 | 0.9016 |
| **ROC-AUC** | **0.9989** | **0.9834** | See D3 | 0.9985 |
| **Best Iteration** | 249 / 250 | 70 / 250 | 100 trees | N/A |
| **Threshold 0.50 Precision** | 0.6101 | 0.3915 | - | 0.3953 |
| **Threshold 0.50 Recall** | 0.9533 | 0.8558 | - | 0.9850 |
| **Threshold 0.50 F1** | 0.7441 | 0.5373 | - | 0.5642 |
| **Threshold 0.50 FPR** | 0.68% | 1.49% | - | 1.69% |
| **Optimal F1 Score** | **0.8734** (th=0.85) | **0.7326** (th=0.90) | - | 0.7778 |
| **Training Latency** | 26.32s | 4.74s | - | 7.91s |
| **Inference Latency** | 3.24 ms / 1k | 0.77 ms / 1k | - | 0.31 ms / 1k |
