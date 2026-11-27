# FinEye — Feature-to-Backend Compatibility Matrix

## 1. Overview and Architecture Principles
This matrix details the compatibility and mapping between features engineered from the BankSim transaction dataset (`E:\FinEye\ml\`) and FinEye's production backend feature contract (`E:\FinEye\backend\app\services\feature_service.py` and `ml_service.py`).

### Fundamental Rules
1. **Simulation Steps $\neq$ Clock Time**: BankSim simulation steps represent discrete simulation cycles (0 to 179). They must **never** be equated to 24 clock hours or calendar dates. Any step-based temporal feature mapped to the backend is an **experimental proxy**, not an operational production equivalent.
2. **Missing Signals are Explicitly Missing**: BankSim lacks device telemetry, geolocation variability, timestamp hours, and calendar dates. In accordance with strict engineering standards, the backend adapter preserves unavailable signals as `None` / `NaN`. They are **never** silently converted to `False`, `0`, or fabricated default values.
3. **No Target Leakage**: Ground truth labels (`fraud`) are completely decoupled and never used as input features or in graph/network calculations.

---

## 2. Feature Compatibility Table

| Backend Schema Feature | Backend Type | BankSim Mapped Field | Compatibility Status | Formula / Operational Semantics | Handling of Missing / Edge Cases |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `customer_transaction_count_24h` | `int` | `customer_tx_count_1step` | **EXPERIMENTAL_PROXY** | Count of transactions by the customer strictly in the previous step: $[s - 1, s - 1]$. | Defaults to `0` if customer had no transactions in step $s - 1$. Same-step transactions excluded. |
| `customer_transaction_count_7d` | `int` | `customer_tx_count_7step` | **EXPERIMENTAL_PROXY** | Count of transactions by customer in previous 7 steps: $[s - 7, s - 1]$. | Defaults to `0` if customer had no transactions in prior 7 steps. Same-step transactions excluded. |
| `customer_average_amount_30d` | `float` | `customer_avg_amount_30step` | **EXPERIMENTAL_PROXY** | Moving average transaction amount in previous 30 steps: $[s - 30, s - 1]$. | Preserved strictly as `None` / `NaN` if count in 30-step window is 0. Never fabricated. |
| `amount_deviation_ratio` | `float` | `amount_deviation_ratio` | **DIRECT_MATCH** | $\frac{\text{amount}}{\text{customer\_avg\_amount\_30step}}$ | Preserved strictly as `None` / `NaN` if historical average is missing or zero. Binary indicator `is_amount_deviation_ratio_missing` tracks missingness. |
| `customer_amount_total_24h` | `float` | `customer_amt_total_1step` | **EXPERIMENTAL_PROXY** | Total monetary amount transacted by customer in previous step: $[s - 1, s - 1]$. | Defaults to `0.0` if no transactions occurred in step $s - 1$. |
| `new_beneficiary` | `bool` | `is_new_merchant` | **PROXY_MAPPED** | `True` (1) if customer has never interacted with this merchant in any strictly earlier step ($t < s$); `False` (0) otherwise. | For a customer's first transaction with merchant $M$, evaluates to `True`. Subsequent steps evaluate to `False`. |
| `account_age_days` | `int` | `customer_tenure_steps` | **EXPERIMENTAL_PROXY** | Customer simulation tenure: $s - \text{first\_observed\_step}$. | Evaluates to `0` at the customer's first observed step, incrementing by 1 for each simulation step elapsed. |
| `new_device` | `bool` | None | **UNSUPPORTED_MISSING** | Hardware identifier comparison with customer history. | **Missing in BankSim**. Preserved strictly as `None` / `NaN`. Never fabricated as `False`. |
| `new_location` | `bool` | None | **UNSUPPORTED_MISSING** | Geographic origin comparison with customer history. | **Missing in BankSim** (`zipcodeOri` is constant `28007`). Preserved strictly as `None` / `NaN`. |
| `transaction_hour` | `int` | None | **UNSUPPORTED_MISSING** | 24-hour clock hour of execution (0–23). | **Missing in BankSim**. Preserved strictly as `None` / `NaN`. Never fabricated as `12` or night hour. |
| `is_weekend` | `bool` | None | **UNSUPPORTED_MISSING** | Calendar Saturday or Sunday indicator. | **Missing in BankSim**. Preserved strictly as `None` / `NaN`. Never fabricated as `False`. |

---

## 3. Native Model Features (Production ML Extensions)
These additional features are engineered for the standalone ML model in `E:\FinEye\ml\` to maximize detection capability beyond the minimal backend baseline:

| Feature Name | Type | Source / Definition | Purpose |
| :--- | :--- | :--- | :--- |
| `log_amount` | `float` | $\ln(1 + \max(0, \text{amount}))$ | Compresses extreme skewness in transaction monetary amounts. |
| `customer_tx_count_30step` | `float` | Transactions in $[s - 30, s - 1]$ | Long-term customer velocity baseline. |
| `customer_amt_total_30step` | `float` | Total amount in $[s - 30, s - 1]$ | Long-term customer expenditure baseline. |
| `is_amount_deviation_ratio_missing` | `int` | $1$ if deviation ratio is `NaN`, else $0$ | Explicit indicator for cold-start customer risk. |
| `customer_prior_merchant_degree` | `float` | Distinct merchants visited strictly prior to step $s$ | Customer connectivity and counterparty dispersion. |
| `merchant_prior_customer_degree` | `float` | Distinct customers transacting with merchant prior to step $s$ | Merchant popularity, maturity, and counterparty volume. |
| `merchant_tx_count_30step` | `float` | Transactions processed by merchant in $[s - 30, s - 1]$ | Merchant velocity and surge detection. |
| `age_cleaned` | `category` | Binned age bracket with 'U' mapped to 'UNKNOWN' | Customer demographic profiling. |
| `gender_cleaned` | `category` | Gender code ('M', 'F', 'E', 'UNKNOWN') | Enterprise vs individual counterparty profiling. |
| `category` | `category` | 15 spending categories (e.g. transportation, travel) | Category risk profiling. |
