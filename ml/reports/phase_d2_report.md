# FinEye — Phase D2: Feature Importance & Ablation Report

## 1. Executive Summary

Phase D2 performed an in-depth empirical investigation of feature importances, permutation importance, and feature family ablations across both **Contract A (93 features)** and **Contract B (10 features)**.

### Breakthrough Discoveries:
1. **Transaction Amount is the Dominant Predictive Anchor**:
   - In Contract B, permuting `amount` causes a catastrophic **-0.5769 drop in PR-AUC** (from 0.7001 down to ~0.1232). Without transaction amount, fraud separability collapses.
2. **`new_beneficiary` Multiplies Fraud Odds by 8.17x**:
   - In Model B, `new_beneficiary` has a coefficient of **+2.1002** ($\text{Odds Ratio} = e^{2.1002} = \mathbf{8.17\times}$). First-time counterparty interactions represent the single highest per-feature risk multiplier.
3. **Demographics are Pure Noise**:
   - Ablating all 12 demographic features (`age_cleaned` and `gender_cleaned`) actually **improved PR-AUC from 0.9016 to 0.9030** (+0.0014). Synthetic demographic brackets contribute zero real fraud detection value.
4. **Graph Features Contribute Only Marginally in Linear Models**:
   - Ablating all 4 bipartite graph features caused only a negligible **-0.0041 drop in PR-AUC** (0.9016 $\rightarrow$ 0.8975).
5. **The Bridge Candidate (`Contract B + Merchant Category`) Recovers Over 40% of the Performance Gap**:
   - Adding 15 merchant category one-hot indicators to Contract B's 10 features jumps PR-AUC from **0.7001 $\rightarrow$ 0.7814 (+0.0813)**.
   - Crucially, FinEye's backend database **already stores `merchant_category` on `Transaction`** (`tx.merchant_category`). This means production can achieve 0.7814 PR-AUC without requiring complex graph engines or synthetic merchant IDs!

---

## 2. Model Coefficient & Odds Ratio Analysis

Logistic regression coefficients directly indicate the directional impact on the log-odds of fraud:
$$\text{Log-Odds}(\text{Fraud}) = \beta_0 + \sum_{i=1}^M \beta_i x_i, \quad \text{Odds Ratio} = e^{\beta_i}$$

### Model B: All 10 Features (Backend-Aligned Experimental Proxy)

| Feature | Coefficient ($\beta$) | Odds Ratio ($e^\beta$) | Interpretation & Risk Mechanism |
| :--- | :---: | :---: | :--- |
| `new_beneficiary` | **+2.1002** | **8.17x** | **Highest Risk Driver**: Transacting with a previously unseen counterparty multiplies fraud odds by over 8 times. |
| `is_amount_deviation_ratio_missing` | **+0.7004** | **2.01x** | **Cold-Start Penalty**: New accounts / customers with no 30-day history face 2.0x higher baseline fraud odds. |
| `amount` | **+0.6993** | **2.01x** | **Monetary Anomaly**: Each unit increase in robust-scaled amount doubles fraud odds. |
| `account_age_days` | **+0.4299** | **1.54x** | Higher simulation tenure shows slight positive correlation with target in BankSim. |
| `customer_transaction_count_24h` | **-0.3457** | **0.71x** | High 24-hour transaction frequency slightly suppresses fraud odds (routine high-velocity legitimate users). |
| `customer_average_amount_30d` | **+0.1259** | **1.13x** | Customers with higher average tickets show slightly higher exposure to large fraud attempts. |
| `log_amount` | **+0.0952** | **1.10x** | Reinforces the non-linear high-amount risk penalty. |
| `customer_transaction_count_7d` | **-0.0761** | **0.93x** | Weekly velocity baseline. |
| `customer_amount_total_24h` | **+0.0460** | **1.05x** | 24-hour total spend. |
| `amount_deviation_ratio` | **-0.0106** | **0.99x** | Near neutral in a purely linear model (captured non-linearly via raw amount and 30d avg). |

### Model A: Top Positive & Negative Risk Drivers (Contract A — 93 Features)

- **Top Positive Drivers (Increases Fraud Odds)**:
  - `cat__merchant_M480139044`: $\beta = +5.4677$ ($\text{Odds Ratio} = \mathbf{236.92\times}$)
  - `cat__merchant_M547558035`: $\beta = +4.3401$ ($\text{Odds Ratio} = \mathbf{76.71\times}$)
  - `cat__category_es_leisure`: $\beta = +3.8219$ ($\text{Odds Ratio} = \mathbf{45.69\times}$)
  - `cat__category_es_travel`: $\beta = +2.7844$ ($\text{Odds Ratio} = \mathbf{16.19\times}$)
  - `cat__category_es_sportsandtoys`: $\beta = +2.4812$ ($\text{Odds Ratio} = \mathbf{11.96\times}$)
- **Top Negative Drivers (Decreases Fraud Odds — Legitimate Spending Anchors)**:
  - `cat__category_es_transportation`: $\beta = -7.4919$ ($\text{Odds Ratio} \approx \mathbf{0.0006\times}$) — Transportation is overwhelmingly legitimate in BankSim.
  - `cat__merchant_M1946091778`: $\beta = -5.2113$ ($\text{Odds Ratio} \approx \mathbf{0.0055\times}$)
  - `cat__category_es_food`: $\beta = -3.2144$ ($\text{Odds Ratio} \approx \mathbf{0.0402\times}$)

---

## 3. Permutation Importance Analysis (Validation PR-AUC Drop)

Permutation importance measures how much the validation PR-AUC degrades when a feature's values are randomly shuffled (breaking its relationship with the target):

### Contract B (10 Features)

| Feature Rank | Feature Name | Mean PR-AUC Drop ($\Delta$) | Std Dev ($\pm$) | Relative Impact |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `amount` | **+0.5769** | $\pm 0.0020$ | **Critical Backbone** (Accounts for >80% of model performance) |
| **2** | `customer_average_amount_30d` | **+0.0709** | $\pm 0.0049$ | **Primary Baseline Anchor** |
| **3** | `new_beneficiary` | **+0.0193** | $\pm 0.0005$ | **Counterparty Risk Anchor** |
| **4** | `is_amount_deviation_ratio_missing`| **+0.0016** | $\pm 0.0000$ | Cold-start signal |
| **5** | `log_amount` | **+0.0016** | $\pm 0.0003$ | Scale regularization |
| **6** | `customer_transaction_count_7d` | **+0.0011** | $\pm 0.0003$ | Velocity signal |
| **7** | `customer_transaction_count_24h`| **+0.0007** | $\pm 0.0007$ | Recent velocity |
| **8** | `amount_deviation_ratio` | **-0.0001** | $\pm 0.0000$ | Redundant with amount & 30d avg in linear model |
| **9** | `customer_amount_total_24h` | **-0.0002** | $\pm 0.0005$ | Collinear with 24h count & amount |
| **10** | `account_age_days` | **-0.0015** | $\pm 0.0002$ | Weak correlation |

---

## 4. Feature Family Ablation Experiments

To systematically test the value of each feature group, we trained separate Logistic Regression models on the training split with specific feature families removed, evaluating each on the validation split:

| Experiment Name | Features Evaluated | Feature Count | Validation PR-AUC | Validation ROC-AUC | Impact Relative to Full Model ($\Delta$ PR-AUC) | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Full Contract A** | All 93 features | 93 | **0.9016** | 0.9985 | Baseline (0.0000) | Maximum benchmark. |
| **Ablate Demographics** | All features except age & gender | **81** | **0.9030** | **0.9985** | **+0.0014 (Improved)** | Age and gender are unhelpful noise in BankSim. |
| **Ablate Customer Velocity** | All features except customer history | **85** | **0.9043** | **0.9984** | **+0.0027 (Improved)** | Historical customer aggregates were slightly redundant with amount. |
| **Ablate Merchant Category** | All features except 15 category columns | 78 | **0.9019** | 0.9985 | **+0.0003** | When 50 merchant IDs are present, categories are redundant (each merchant belongs to 1 category). |
| **Ablate Graph Features** | All features except counterparty degrees | 89 | **0.8975** | 0.9985 | **-0.0041** | Minimal drop; linear models do not exploit graph topology well. |
| **Ablate Merchant Identities**| All features except 50 synthetic IDs | **43** | **0.8259** | 0.9959 | **-0.0757** | 50 synthetic merchant IDs drive ~0.075 PR-AUC, but cannot be transferred to production. |
| **Bridge Candidate (Contract B + Category)** | 10 Contract B features + 15 Merchant Categories | **25** | **0.7814** | **0.9949** | **+0.0813 vs Contract B** | **Recovers 40% of the entire performance gap** without synthetic merchant IDs or graph engines! |

---

## 5. Architectural Recommendations for FinEye

1. **Drop Demographics**:
   - `age` and `gender` should not be prioritized for FinEye's backend database. They provide zero marginal value for fraud detection.
2. **Prioritize `merchant_category` for Contract B**:
   - The Bridge Candidate (25 features) proves that `merchant_category` provides the largest clean boost (+0.0813 PR-AUC) to Contract B.
   - Because `merchant_category` already exists in FinEye's database schema (`Transaction.merchant_category`), this represents the highest ROI bridge to production performance.
3. **Tree-Based Models are Needed (Phase D3 & D4)**:
   - Logistic regression achieved 0.9016 (Contract A) and 0.7001 (Contract B) linearly.
   - However, fraud detection relies heavily on interaction effects (e.g., high amount *specifically* in `es_travel` or combined with a first-time counterparty).
   - In **Phase D3 (Random Forest)** and **Phase D4 (XGBoost)**, non-linear decision trees are expected to capture these interactions automatically.

---

## 6. Unit Test Results

The test suite now includes 19 automated tests covering Phases B, C, D1, and D2:

```text
======================= 19 passed in 4.19s =======================
ml/tests/test_d1_logistic_regression.py::test_model_a_contract_a_inference PASSED
ml/tests/test_d1_logistic_regression.py::test_model_b_contract_b_inference PASSED
ml/tests/test_d1_logistic_regression.py::test_feature_contracts_metadata_integrity PASSED
ml/tests/test_d2_feature_importance.py::test_d2_coefficients_structure PASSED
ml/tests/test_d2_feature_importance.py::test_d2_permutation_importance PASSED
ml/tests/test_d2_feature_importance.py::test_d2_ablation_experiments PASSED
... (all remaining tests passed)
```

---

## 7. Next Step & Permission Request

Phase D2 is complete. All metrics, ablations, reports, and tests are committed.

Do you approve proceeding to **Phase D3**:
> **D3: Random Forest Training & Comparison**
*(Training Random Forest independently on Contract A [93 features] and Contract B [10 features], evaluating on the validation split, and benchmarking against the Logistic Regression baselines)*?

*I will wait for your explicit permission before executing Phase D3.*
```
ml/reports/phase_d2_feature_importance.json
ml/reports/phase_d2_report.md
ml/tests/test_d2_feature_importance.py
```