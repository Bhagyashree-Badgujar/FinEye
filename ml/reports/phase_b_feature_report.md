# FinEye — Phase B: Feature Engineering Completion Report

## 1. Executive Summary

Phase B (Production-Quality Feature Engineering) has been implemented and validated on the full BankSim dataset (`594,643` records). The pipeline generates 25 leakage-safe features in **7.10 seconds**, strictly respects chronological causality, avoids future-data leakage, and preserves row alignment.

All 7 unit tests passed in **3.12 seconds** without modifying any backend code, backend dependencies, or database schemas.

---

## 2. Implemented Modules (`ml/src/`)

The feature engineering architecture is organized modularly under `E:\FinEye\ml\src\`:

- [`transaction_features.py`](file:///E:/FinEye/ml/src/features/transaction_features.py):
  - Cleans string quotes from BankSim raw records (`customer`, `merchant`, `category`, `age`, `gender`).
  - Standardizes unknown demographics (`'U'` $\rightarrow$ `'UNKNOWN'`).
  - Computes numerical transforms: safe $\ln(1 + \max(0, \text{amount}))$.
  - Drops constant zero-variance columns (`zipcodeOri`, `zipMerchant`) after verifying zero variance across all rows.
  - Strictly decouples and isolates the `fraud` ground truth target.

- [`history_features.py`](file:///E:/FinEye/ml/src/features/history_features.py):
  - **Simultaneity Convention**: All transactions within the same simulation step are treated as simultaneous. Neither transaction has access to the other's amount or occurrence.
  - **Prior-Step Restriction**: Windows are strictly calculated over prior steps: $[s - 1, s - 1]$, $[s - 7, s - 1]$, and $[s - 30, s - 1]$.
  - Calculates customer transaction counts (`count_1step`, `count_7step`, `count_30step`) and transaction totals (`amt_1step`, `amt_7step`, `amt_30step`).
  - Calculates customer moving average `customer_avg_amount_30step` and `amount_deviation_ratio`.
  - Safely handles zero/missing historical averages: preserved as `NaN` (never fabricated). Includes explicit binary indicator `is_amount_deviation_ratio_missing`.
  - Computes `customer_tenure_steps` ($s - \text{first\_step}$) and `is_new_merchant` ($1$ if pair has never appeared in any step $t < s$, else $0$).

- [`graph_features.py`](file:///E:/FinEye/ml/src/features/graph_features.py):
  - Avoids future-data leakage by bypassing the static `banksim_graph.csv` file (which lacks temporal steps).
  - Dynamically extracts chronological bipartite network features from `banksim_transactions.csv` using strictly prior transactions ($t < s$):
    - `customer_prior_merchant_degree`: distinct merchants visited prior to step $s$.
    - `merchant_prior_customer_degree`: distinct customers serving prior to step $s$.
    - `merchant_tx_count_30step`: transaction volume processed by the merchant in $[s - 30, s - 1]$.
  - **Zero Target Leakage**: Network features never use ground-truth `fraud` labels.

- [`backend_adapter.py`](file:///E:/FinEye/ml/src/features/backend_adapter.py):
  - Maps BankSim features to FinEye's backend contract (`prepare_feature_dict` / `TransactionFeature`).
  - Documents experimental step proxies (`customer_transaction_count_24h` $\leftarrow$ `count_1step`).
  - Preserves unavailable signals (`new_device`, `new_location`, `transaction_hour`, `is_weekend`) as `None` / `NaN`. Never fabricates `False` or mock hours.

- [`pipeline.py`](file:///E:/FinEye/ml/src/pipeline.py):
  - Unified pipeline orchestrator.
  - Assigns deterministic `row_id`, separates `y` (`fraud`), performs vectorized merges, verifies bitwise row alignment, and asserts zero leakage into `X`.

---

## 3. Unit Test Verification Results (`ml/tests/`)

Tests were executed using the system Python test runner (`pytest 9.1.1`):

```text
============================= test session starts =============================
platform win32 -- Python 3.12.4, pytest-9.1.1, pluggy-1.6.0
rootdir: E:\FinEye
collected 7 items

ml/tests/test_feature_engineering.py::test_first_transaction_features PASSED          [ 14%]
ml/tests/test_feature_engineering.py::test_same_step_simultaneity PASSED              [ 28%]
ml/tests/test_feature_engineering.py::test_future_leakage_exclusion PASSED            [ 42%]
ml/tests/test_feature_engineering.py::test_zero_amount_and_missing_average PASSED     [ 57%]
ml/tests/test_feature_engineering.py::test_target_isolation_and_row_integrity PASSED  [ 71%]
ml/tests/test_feature_engineering.py::test_backend_adapter_preserves_missing_signals PASSED [ 85%]
ml/tests/test_feature_engineering.py::test_graph_features_temporal_cutoff PASSED      [100%]

============================== 7 passed in 3.12s ==============================
```

### Coverage Highlights
1. **First-seen customer behavior**: Verified counts = 0, totals = 0, tenure = 0, historical average = `NaN`, deviation ratio = `NaN`, missingness indicator = 1, `is_new_merchant` = 1.
2. **Same-step simultaneity**: Verified two transactions at step 2 for the same customer cannot see each other; both see identical prior history from steps 0–1.
3. **Future step exclusion**: Adding transactions at step 5 and step 10 does not alter features computed for steps 0 and 2.
4. **Counterparty dynamics**: First interaction with merchant $M$ evaluates to `is_new_merchant = 1`; subsequent interactions evaluate to `0`.
5. **Backend adapter missingness**: Asserted `new_device`, `new_location`, `transaction_hour`, and `is_weekend` evaluate to `None` / `NaN` and are never coerced to `False`.

---

## 4. Full Dataset Execution Metrics

Execution run against `ml/data/raw/banksim_transactions.csv`:

- **Input Dataset**: 594,643 rows $\times$ 10 raw columns (loaded in 0.77s).
- **Pipeline Execution Time**: **7.10 seconds** across all 594,643 records.
- **Feature Matrix $X$ Shape**: `(594643, 25)`
- **Target Vector $y$ Shape**: `(594643,)`
- **Class Distribution**:
  - Legitimate (`0`): 587,443 (98.7892%)
  - Fraud (`1`): 7,200 (1.2108%)
- **Backend Adapter Execution Time**: **0.04 seconds**.

### Generated Feature Audit & Missing Values

| Feature Column | Data Type | Missing Count | Exact Reason / Notes |
| :--- | :--- | :--- | :--- |
| `row_id` | `int32` | 0 | Deterministic index preserving row alignment |
| `step` | `int32` | 0 | Simulation cycle (0–179) |
| `customer` | `string` | 0 | Clean customer identifier (4,112 unique) |
| `merchant` | `string` | 0 | Clean merchant identifier (50 unique) |
| `category` | `string` | 0 | 15 merchant transaction categories |
| `amount` | `float64` | 0 | Continuous transaction amount |
| `log_amount` | `float64` | 0 | $\ln(1 + \max(0, \text{amount}))$ |
| `age` | `string` | 0 | Raw age category ('0'–'6', 'U') |
| `age_cleaned` | `string` | 0 | 'U' standardized to 'UNKNOWN' |
| `gender` | `string` | 0 | Raw gender code ('M', 'F', 'E', 'U') |
| `gender_cleaned` | `string` | 0 | 'U' standardized to 'UNKNOWN' |
| `customer_tenure_steps` | `int32` | 0 | Simulation steps since customer's first transaction |
| `is_new_merchant` | `int32` | 0 | 1 if pair has never appeared in any step $t < s$, else 0 |
| `customer_tx_count_1step` | `float64` | 0 | Transactions in $[s - 1, s - 1]$ |
| `customer_amt_total_1step` | `float64` | 0 | Monetary total in $[s - 1, s - 1]$ |
| `customer_tx_count_7step` | `float64` | 0 | Transactions in $[s - 7, s - 1]$ |
| `customer_amt_total_7step` | `float64` | 0 | Monetary total in $[s - 7, s - 1]$ |
| `customer_tx_count_30step` | `float64` | 0 | Transactions in $[s - 30, s - 1]$ |
| `customer_amt_total_30step` | `float64` | 0 | Monetary total in $[s - 30, s - 1]$ |
| `customer_avg_amount_30step` | `float64` | **5,028** | Mathematically 0 prior transactions in $[s-30, s-1]$: **4,160** at first-observed step (tenure = 0) + **868** following >=30-step inactivity gaps |
| `amount_deviation_ratio` | `float64` | **5,028** | Ratio $\frac{\text{amount}}{\text{avg\_30step}}$; NaN when avg is NaN or 0 |
| `is_amount_deviation_ratio_missing` | `int32` | 0 | Explicit boolean indicator for missing ratio (1 for the 5,028 rows, 0 otherwise) |
| `customer_prior_merchant_degree` | `float64` | 0 | Unique merchants visited strictly prior to step $s$ |
| `merchant_prior_customer_degree` | `float64` | 0 | Unique customers serving strictly prior to step $s$ |
| `merchant_tx_count_30step` | `float64` | 0 | Transactions processed by merchant in $[s - 30, s - 1]$ |

---

## 5. Safeguard Verification & Integrity Audit

- **Target Leakage**: The target column `fraud` is verified completely absent from $X$.
- **Future Data Leakage**: All rolling matrices and network degrees shift by 1 step, ensuring step $s$ transactions only aggregate information from steps $0 \le t < s$.
- **Database & Environment Preservation**:
  - No changes were made to `backend/`, Alembic migrations, database schemas, `.env`, or Supabase.
  - Zero packages installed; verified using the existing environment.
  - No models trained; no thresholds tuned.

---


## 6. Prospective Phase C Split Verification & Class Distribution

An empirical simulation of the prospective chronological split on the full BankSim dataset was audited:

| Split Segment | Simulation Steps | Total Transactions | Proportion (%) | Legitimate (0) | Fraud (1) | Fraud Rate (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train Set** | Steps 0 – 119 | 374,914 | 63.05% | 370,114 | 4,800 | **1.2803%** |
| **Validation Set** | Steps 120 – 149 | 108,423 | 18.23% | 107,223 | 1,200 | **1.1068%** |
| **Test Set** | Steps 150 – 179 | 111,306 | 18.72% | 110,106 | 1,200 | **1.0781%** |
| **Full Dataset** | Steps 0 – 179 | 594,643 | 100.00% | 587,443 | 7,200 | **1.2108%** |

- Consistent fraud incidence (~1.08% to 1.28%) across all three chronologically ordered partitions confirms split balance without breaking temporal causality.
- No cross-split leakage: the test split will remain completely sealed and untouched during preprocessing fitting and model training.

## 7. Recommended Next Phase: Phase C (Data Preparation)

With production-quality features extracted, verified, and benchmarked, the next approved step is **Phase C — Data Preparation**:
1. **Chronological Splitting**: Define leakage-safe train (e.g., steps 0–120, ~67%), validation (e.g., steps 121–150, ~17%), and test (e.g., steps 151–179, ~17%) splits based on simulation steps.
2. **Preprocessing Pipeline**: Fit categorical encoders (One-Hot / Target / Ordinal) and scalers (StandardScaler / RobustScaler) **strictly on the training split**, then transform validation and test splits without leakage.
3. **Handle Missing Indicators**: Appropriately impute `customer_avg_amount_30step` and `amount_deviation_ratio` using median/zero while retaining `is_amount_deviation_ratio_missing`.
4. **Isolate Test Split**: Seal the test set for final evaluation in Phase D/E.
