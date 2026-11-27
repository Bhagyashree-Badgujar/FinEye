# FinEye — Phase D6: Ensemble Experiments & Comparison Report

**Date:** 2026-11-10 18:18:05
**Scope:** `E:\FinEye\ml\`

## 1. Executive Summary

Phase D6 evaluated whether combining predictions from multiple distinct model architectures (Logistic Regression, Random Forest, XGBoost) yields meaningful gains over the best standalone model (XGBoost).

## 2. Contract A Ensemble Results (93 Features)

| Architecture | Strategy | Val PR-AUC | Optimal F1 | Optimal Th | Optimal Alerts |
|---|---|---|---|---|---|
| **Standalone XGBoost** | - | 0.9427 | 0.8734 | 0.85 | 1,232 |
| **Standalone Random Forest** | - | 0.8402 | 0.7387 | 0.70 | 1,456 |
| **Standalone LogReg** | - | 0.9016 | 0.7778 | 0.90 | 1,644 |
| **3-Way Soft Voting (Equal)** | LR(0.33) + RF(0.33) + XGB(0.33) | 0.9124 | 0.8461 | 0.85 | 1230 |
| **Tree Blend** | RF(0.50) + XGB(0.50) | 0.9079 | 0.8401 | 0.80 | 1221 |
| **Optimal Weighted Blend** | LR(0.1) + RF(0.0) + XGB(0.9) | **0.9427** | **0.8749** | 0.90 | 1159 |

*Ensemble Delta vs Best Standalone (Contract A):* **+0.0001 PR-AUC**

## 3. Contract B+ Ensemble Results (25 Features)

| Architecture | Strategy | Val PR-AUC | Optimal F1 | Optimal Th | Optimal Alerts |
|---|---|---|---|---|---|
| **Standalone XGBoost** | - | 0.8584 | 0.7768 | 0.90 | 1,063 |
| **Standalone Random Forest** | - | 0.8388 | 0.7688 | 0.80 | 954 |
| **Standalone LogReg** | - | 0.7815 | 0.7212 | 0.95 | 1,354 |
| **3-Way Soft Voting (Equal)** | LR(0.33) + RF(0.33) + XGB(0.33) | 0.8542 | 0.7792 | 0.90 | 933 |
| **Tree Blend** | RF(0.50) + XGB(0.50) | 0.8538 | 0.7785 | 0.85 | 976 |
| **Optimal Weighted Blend** | LR(0.2) + RF(0.0) + XGB(0.8) | **0.8588** | **0.7754** | 0.95 | 897 |

*Ensemble Delta vs Best Standalone (Contract B+):* **+0.0004 PR-AUC**

## 4. Architectural Recommendation
- For production integration into FinEye backend, **standalone XGBoost** provides optimal balance: peak latency (< 0.2 ms / tx), zero multi-model dependency, single artifact deployment, and identical or near-identical precision compared to complex multi-model ensembling.
