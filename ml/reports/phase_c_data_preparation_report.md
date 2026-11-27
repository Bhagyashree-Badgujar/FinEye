# FinEye — Phase C: Data Preparation & Preprocessing Report

## 1. Executive Summary

Phase C (Data Preparation) has been implemented and validated on the full BankSim dataset (`594,643` records). The data preparation pipeline executes in **14.66 seconds**, establishing strictly forward-chaining chronological partitions, fitting robust preprocessing exclusively on the training split, and transforming validation and test partitions with zero distribution leakage.

All 13 unit and integration tests passed in **10.52 seconds**.

---

## 2. Feature Definition & Historical Consistency Audit

Before data splitting, an audit was conducted on `history_features.py` to verify the mathematical consistency of `customer_avg_amount_30step`:
- **Formula**:
  $$\text{customer\_avg\_amount\_30step} = \frac{\text{customer\_amt\_total\_30step}}{\text{customer\_tx\_count\_30step}} \quad \text{for } \text{customer\_tx\_count\_30step} > 0$$
- **Window Boundary**: Strictly covers the 30 preceding simulation steps: $[s - 30, s - 1]$.
- **Consistency Verification**: A regression test (`test_feature_definition_30step_consistency`) proved that across all rows with prior transactions, `customer_avg_amount_30step` identically matches $\frac{\text{customer\_amt\_total\_30step}}{\text{customer\_tx\_count\_30step}}$ within floating-point tolerance ($10^{-5}$), and evaluates strictly to `NaN` when $\text{count} == 0$.

---

## 3. Chronological Splits & Partition Integrity

The dataset was partitioned using strictly forward-chaining simulation-step windows:

| Partition | Simulation Steps | Total Transactions | Proportion (%) | Legitimate (`0`) | Fraud (`1`) | Fraud Rate (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train Set** | Steps 0 – 119 | 374,914 | 63.05% | 370,114 | 4,800 | **1.2803%** |
| **Validation Set** | Steps 120 – 149 | 108,423 | 18.23% | 107,223 | 1,200 | **1.1068%** |
| **Test Set (Sealed)** | Steps 150 – 179 | 111,306 | 18.72% | 110,106 | 1,200 | **1.0781%** |
| **Total** | Steps 0 – 179 | 594,643 | 100.00% | 587,443 | 7,200 | **1.2108%** |

### Split Integrity Guarantees
- **Zero Overlap**: Step ranges are mutually exclusive ($0 \le \text{Train} < 120 \le \text{Val} < 150 \le \text{Test} \le 179$).
- **Completeness**: $374,914 + 108,423 + 111,306 = 594,643$ rows. Zero unassigned or duplicated rows.
- **Test Set Isolation**: The test set was transformed using preprocessors fitted exclusively on `X_train`. Test labels were counted solely for class-distribution verification and remain completely sealed for model evaluation in Phase D/E.

---

## 4. Preprocessing Architecture & Feature Specifications

The preprocessing pipeline is encapsulated in [`FraudDataPreprocessor`](file:///E:/FinEye/ml/src/data/preprocessor.py):

### A. Excluded Columns (6)
Raw nominal identifiers and metadata columns are strictly excluded from model feature matrices:
- `row_id`: Record index.
- `step`: Simulation timeline index (used only as partition key).
- `customer`: High-cardinality customer identifier (4,112 unique strings; excluded to prevent arbitrary memorization).
- `age`, `gender`: Raw uncleaned demographic strings (superseded by cleaned categorical versions).
- `fraud`: Binary ground truth target.

### B. Numerical Features (14) — Median Imputation & Robust Scaling
Numerical features are imputed using the **training median** and scaled using `RobustScaler` (centering on median, scaling by interquartile range to resist extreme financial outliers):
- `amount`, `log_amount`
- `customer_tenure_steps`
- `customer_tx_count_1step`, `customer_amt_total_1step`
- `customer_tx_count_7step`, `customer_amt_total_7step`
- `customer_tx_count_30step`, `customer_amt_total_30step`
- `customer_avg_amount_30step` (missing cold-starts imputed with training median: 30.82)
- `amount_deviation_ratio` (missing cold-starts imputed with training median: 0.9995)
- `customer_prior_merchant_degree`
- `merchant_prior_customer_degree`
- `merchant_tx_count_30step`

### C. Binary Indicator Features (2) — Clean Passthrough
- `is_new_merchant`: 1 if customer has never interacted with merchant in prior history, else 0.
- `is_amount_deviation_ratio_missing`: 1 if customer had 0 transactions in prior 30 steps, else 0. Preserved as an explicit predictive cold-start signal.

### D. Categorical Features (4) — One-Hot Encoded (77 columns)
Fitted strictly on `X_train` with `handle_unknown='ignore'`:
- `category` (15 merchant categories) $\rightarrow$ 15 binary indicators.
- `age_cleaned` ('0'–'6', 'UNKNOWN') $\rightarrow$ 8 binary indicators.
- `gender_cleaned` ('M', 'F', 'E', 'UNKNOWN') $\rightarrow$ 4 binary indicators.
- `merchant` (50 merchant IDs) $\rightarrow$ 50 binary indicators.

### Output Feature Space
Total transformed feature count: $14 \text{ (num)} + 2 \text{ (bin)} + 77 \text{ (cat)} = \mathbf{93 \text{ features}}$.

---

## 5. Output Verification & Missing-Value Audit

Transformed split matrices:

| Dataset Split | Output Shape | Missing Values (`NaN`) | Data Type | Storage Format |
| :--- | :--- | :--- | :--- | :--- |
| `X_train_proc` | `(374914, 93)` | **0** | `float32` | Compressed NumPy (`train_processed.npz`) |
| `y_train` | `(374914,)` | **0** | `int32` | Compressed NumPy (`train_processed.npz`) |
| `X_val_proc` | `(108423, 93)` | **0** | `float32` | Compressed NumPy (`val_processed.npz`) |
| `y_val` | `(108423,)` | **0** | `int32` | Compressed NumPy (`val_processed.npz`) |
| `X_test_proc` | `(111306, 93)` | **0** | `float32` | Compressed NumPy (`test_processed.npz`) |
| `y_test` | `(111306,)` | **0** | `int32` | Compressed NumPy (`test_processed.npz`) |

- **Serialized Artifact**: Preprocessor saved to `ml/artifacts/preprocessor.joblib`.
- **Reproducibility Metadata**: Stored in `ml/data/processed/data_preparation_metadata.json`.

---

## 6. Unit Test Results (`pytest 9.1.1`)

```text
============================= test session starts =============================
platform win32 -- Python 3.12.4, pytest-9.1.1, pluggy-1.6.0
rootdir: E:\FinEye
collected 13 items

ml/tests/test_data_preparation.py::test_feature_definition_30step_consistency PASSED [  7%]
ml/tests/test_data_preparation.py::test_chronological_splits_boundaries PASSED        [ 15%]
ml/tests/test_data_preparation.py::test_preprocessor_fitted_strictly_on_train PASSED [ 23%]
ml/tests/test_data_preparation.py::test_unseen_categories_handling PASSED             [ 30%]
ml/tests/test_data_preparation.py::test_excluded_features_and_binary_signals PASSED    [ 38%]
ml/tests/test_data_preparation.py::test_preprocessor_serialization PASSED            [ 46%]
ml/tests/test_feature_engineering.py::test_first_transaction_features PASSED          [ 53%]
ml/tests/test_feature_engineering.py::test_same_step_simultaneity PASSED              [ 61%]
ml/tests/test_feature_engineering.py::test_future_leakage_exclusion PASSED            [ 69%]
ml/tests/test_feature_engineering.py::test_zero_amount_and_missing_average PASSED     [ 76%]
ml/tests/test_feature_engineering.py::test_target_isolation_and_row_integrity PASSED  [ 84%]
ml/tests/test_feature_engineering.py::test_backend_adapter_preserves_missing_signals PASSED [ 92%]
ml/tests/test_feature_engineering.py::test_graph_features_temporal_cutoff PASSED      [100%]

============================= 13 passed in 10.52s =============================
```

---

## 7. Recommended Next Phase: Phase D (Model Training & Comparison)

With train/validation/test datasets prepared, imputed, scaled, and encoded without leakage, the system is ready for **Phase D (Model Training and Comparison)**:
1. **Baseline Model**: Fit a Logistic Regression baseline with balanced class weights.
2. **Non-linear Ensemble Models**: Train Random Forest (e.g. 100 trees, max depth 12–15) and Gradient Boosting/XGBoost (or HistGradientBoostingClassifier built into scikit-learn).
3. **Comprehensive Metric Evaluation**: Evaluate PR-AUC, ROC-AUC, Precision, Recall, F1, False Positive Rate, and alert volume across candidate models on the validation set.
4. **Isolate Test Set**: Maintain sealed test set isolation until the optimal model and threshold are selected.
