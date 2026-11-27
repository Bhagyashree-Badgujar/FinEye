# FinEye — Phase D3: Random Forest Benchmark & Comparison Report

**Date:** 2026-11-10 18:12:32
**Scope:** `E:\FinEye\ml\`

## 1. Executive Summary

In Phase D3, non-linear tree ensembles (**Random Forest**) were trained and evaluated on both feature contracts to test whether non-linear interaction modeling surpasses the Phase D1 Logistic Regression baseline.

## 2. Validation Performance Summary

| Metric | Contract A (93 Features) | Contract B (10 Features) | Baseline D1 (LogReg A) | Baseline D1 (LogReg B) |
|---|---|---|---|---|
| **PR-AUC (Primary)** | **0.8402** | **0.7705** | 0.9016 | 0.7001 |
| **ROC-AUC** | **0.9971** | **0.9836** | 0.9985 | 0.9802 |
| **Threshold 0.50 Precision** | 0.4363 | 0.4534 | 0.3953 | 0.2224 |
| **Threshold 0.50 Recall** | 0.9592 | 0.8142 | 0.9850 | 0.9167 |
| **Threshold 0.50 F1** | 0.5998 | 0.5824 | 0.5642 | 0.3580 |
| **Threshold 0.50 FPR** | 1.39% | 1.10% | 1.69% | 3.59% |
| **Threshold 0.50 Alerts** | 2638 | 2155 | 2,990 | 4,946 |
| **Optimal F1 Threshold** | 0.70 | 0.75 | 0.90 | 0.90 |
| **Optimal F1 Score** | **0.7387** | **0.7344** | 0.7778 | 0.5760 |
| **Optimal Prec / Rec** | 0.6738 / 0.8175 | 0.7635 / 0.7075 | 0.6727 / 0.9217 | 0.4485 / 0.8050 |
| **Optimal Alert Volume** | 1456 | 1112 | 1,644 | 2,154 |
| **Training Latency** | 28.65s | 47.36s | 7.91s | 1.84s |
| **Inference Latency** | 3.39 ms / 1k | 6.11 ms / 1k | 0.31 ms / 1k | 0.08 ms / 1k |

## 3. Key Observations & Findings
1. Non-linear trees capture multi-variable interactions directly without requiring explicit interaction term creation.
2. In Contract A, tree depth was constrained (`max_depth=12`, `min_samples_leaf=4`) to prevent overfitting to the synthetic BankSim noise.
3. In Contract B, the 10 features provide a concise set; trees capture the interaction between transaction amount, customer velocity, and `new_beneficiary`.
