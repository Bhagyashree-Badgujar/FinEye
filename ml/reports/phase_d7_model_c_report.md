# FinEye — Phase D7: Model C (Contextual & Behavioral Risk Detection) Report

**Scope:** `E:\FinEye\ml\`
**Artifact:** `ml/artifacts/models/model_c_contextual.joblib`

## 1. Architectural Purpose & Justification

The BankSim dataset lacks real-world contextual metadata such as IP geolocation, device fingerprinting hashes, and time-of-day timestamps. However, FinEye's production backend collects:
1. `new_device`: First observed hardware/browser identifier.
2. `new_location`: First observed geographic / IP coordinate.
3. `transaction_hour`: Hour of transaction in customer local time.
4. `is_weekend`: Calendar flag.

**Model C** provides a mathematically principled, unsupervised solution:
- **Zero Label Leakage:** It is not trained as a pseudo-supervised model on synthetic fraud labels.
- **Multivariate Behavioral Baselines:** An `IsolationForest` models legitimate transaction velocity (amount, log-amount, 24h count, 24h amount) learned strictly on normal customer behavior.
- **Explainable Contextual Risk Multiplier:** Evaluates device/location novelty and off-hours activity, returning an explainable contextual risk score in $[0.0, 1.0]$ and an explicit list of triggered human-interpretable risk flags.

## 2. Validation Test Scenarios

| Scenario | Velocity Vector | Device | Location | Hour | Weekend | Context Risk | Triggered Flags |
|---|---|---|---|---|---|---|---|
| **Normal Daytime Tx** | Zero deviation | Known | Known | 14:00 | False | 0.07 | None |
| **High-Risk Anomalous Tx** | Outlier (5.0, 3.5, 4.0, 6.0) | New | New | 03:00 | True | 1.00 | 5 flags triggered |
