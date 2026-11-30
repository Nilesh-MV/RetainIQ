# RetainIQ Model Card

## Model Overview
- **Model artifact:** `models/final_model.pkl` (`0.453 MB`)
- **Model family:** Tuned `XGBClassifier` wrapped in an `sklearn.pipeline.Pipeline` (`ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore", drop="first")` and `StandardScaler`)
- **Frozen config:** `reports/frozen.json` (commit `d018447`, frozen `2026-11-28` prior to test evaluation `4f180f3`)
- **Inputs:** 19 raw telecom customer account, service, billing, and demographic fields (`src/retainiq/schema.py`)
- **Output:** Predicted churn probability in `[0, 1]`, binary outreach decision at frozen threshold `0.25`, and OOF-decile priority tier (`Low < 0.1789`, `Medium 0.1789–0.5169`, `High >= 0.5169`)

## Intended Use
- Prioritize existing telecom subscribers (`tenure >= 1`) for retention outreach campaigns and interactive risk/driver exploration in the RetainIQ Streamlit application (`app/app.py`, `app/pages/1_Customer_Portfolio.py`).
- Portfolio demonstration of tabular ML engineering designed to avoid leakage (upfront split plus strictly in-fold preprocessing, resampling, and tuning), cost-sensitive thresholding, explainability, and reproducibility.

## Out-of-Scope Uses
- **Not for automated adverse actions:** Must not be used to deny service, raise prices, or alter credit/billing terms automatically.
- **Not causal uplift:** Predicts baseline churn risk, not which customers are persuadable by an offer (no randomized treatment/control data exists in the dataset).
- **Not validated for `tenure == 0` signups:** All 11 `tenure == 0` rows in the raw dataset had blank `TotalCharges` and were dropped during cleaning (`src/retainiq/data.py`). Predictions for `tenure == 0` extrapolate and emit warnings.
- **Not production-ready without legal/economic calibration:** Requires real company offer economics, temporal validation, and legal/ethical review of `SeniorCitizen` before live deployment.

## Dataset & Split
- **Source:** Public IBM Telco Customer Churn sample (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`, `7,043` raw rows).
- **Cleaning:** `load_and_clean()` coerces `TotalCharges` to numeric, drops `11` blank rows (`tenure == 0`) and duplicates, drops `customerID`, and maps `Churn` `Yes/No -> 1/0`, leaving **`7,032` rows × `19` features** (`26.58%` churn, `1,869` churners).
- **Split:** Stratified 80/20 split (`split_data()`, `seed=42`) producing **`5,625` training** and **`1,407` locked test** rows (`26.58%` churn in both).

## Training & Selection Procedure
1. **CV design:** 5×3 `RepeatedStratifiedKFold` (`n_splits=5`, `n_repeats=3`, `seed=42`) on the training split only, primary scoring `average_precision` (PR-AUC).
2. **Feature & resampling experiments (`reports/experiments.csv`):** Five candidate features (`tenure_band`, `addon_count`, `average_monthly_spend`, `internet_without_security_support`, `contract_payment_interaction`) improved CV PR-AUC by less than CV std (`<= +0.0046` vs std `~0.014–0.016`) and were excluded. Neither `class_weight="balanced"` (`0.6616`) nor in-pipeline `SMOTE` (`0.6613`) improved PR-AUC over `none` (`0.6627`).
3. **Hyperparameter search (`RandomizedSearchCV`):** Tuned Logistic Regression (`0.6628 ± 0.0163`), Random Forest (`0.6667 ± 0.0158`), and XGBoost (`0.6710 ± 0.0128`). Although all three families lie within one CV std, XGBoost (`max_depth=3`, `n_estimators=400`, `learning_rate=0.02`, `subsample=0.8`, `colsample_bytree=0.6`, `min_child_weight=1`, `reg_lambda=5.0`) achieved the highest mean CV PR-AUC and lowest CV Brier (`0.1330`).
4. **Calibration diagnostics (5-fold train OOF):** Uncalibrated log-loss (`none`, OOF Brier `0.13326`) outperformed `CalibratedClassifierCV(method="isotonic")` (`0.13328`) and `sigmoid` (`0.13463`), so `none` was retained.

## Evaluation Metrics (with 95% Bootstrap CIs)
| Split | Threshold | PR-AUC | ROC-AUC | Recall | Precision | F1 | Brier | Accuracy (Maj: 0.7342) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (`most_frequent`, CV) | 0.50 | 0.2658 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | — | 0.7342 |
| Tuned XGBoost (5×3 CV) | 0.50 | 0.6710 ± 0.0128 | 0.8508 ± 0.0066 | 0.5342 | 0.6701 | 0.5941 | 0.1330 | 0.8062 |
| **Locked Test (`n=1,407`, 1,000-boot 95% CI)** | **0.25** | **0.6580 [0.6097, 0.7070]** | **0.8417 [0.8201, 0.8621]** | **0.8235 [0.7870, 0.8620]** | **0.4881** | **0.6129** | **0.13731** | **0.7235** |
| Locked Test (reference @ `0.50`) | 0.50 | 0.6580 | 0.8417 | 0.5321 | 0.6482 | 0.5844 | 0.13731 | 0.7989 |

- **Confusion matrix (`threshold=0.25`):** `[[710, 323], [66, 308]]` (`631 / 1,407 = 44.85%` targeted; `308 / 374` churners caught).
- **Accuracy note:** Test accuracy at `0.25` (`0.7235`) is intentionally below the majority-class accuracy (`0.7342`) because the cutoff targets expected retention value and recall rather than raw accuracy.

## Threshold Rationale (Illustrative Economics)
Under `BUSINESS_ASSUMPTIONS` (`retained_value=$600`, `offer_cost=$50`, `offer_success=30%`), the theoretical break-even probability is `50 / (0.30 * 600) = 0.2778`. On the training OOF expected-profit curve, profit forms a flat plateau across `0.22–0.27` (`$101,790–$102,800`). Threshold **`0.25`** was frozen in the middle of that plateau rather than chasing a noisy peak (`0.24`), simulating `$23,890` in illustrative test profit (`49.14%` of the `$48,620` oracle) vs. `$0` for no outreach and `-$3,030` for contacting everyone.

## Descriptive Fairness & Group Diagnostics (`reports/fairness_table.csv`)
At frozen threshold `0.25` on the locked test set (1,000-bootstrap 95% CIs; **descriptive only, does not prove fairness or unfairness**):
- **`gender`:** Female (`n=681`, `27.5%` churn): Recall `79.7% [73.9%, 85.4%]`, FPR `31.2% [27.0%, 35.5%]`. Male (`n=726`, `25.8%` churn): Recall `85.0% [79.8%, 89.9%]`, FPR `31.4% [27.3%, 35.4%]`. Between-group differences cross zero (`ΔRecall = +5.35 pp [-2.23, +13.05]`, `ΔFPR = +0.18 pp [-5.74, +5.69]`), though intervals are wide.
- **`SeniorCitizen` (age proxy):** Non-senior `0` (`n=1,175`, `23.7%` churn): flagged `39.6%`, Recall `78.8% [73.7%, 83.6%]`, FPR `27.4% [24.7%, 30.1%]`. Senior `1` (`n=232`, `41.4%` churn): flagged `71.6%`, Recall `92.7% [86.9%, 97.0%]`, FPR `56.6% [48.2%, 65.2%]` (`ΔFPR = +29.19 pp [+20.42, +37.69]`). Mean predicted risk closely matches actual churn within seniors (`41.4%` vs `41.4%`), indicating the FPR gap at a single `0.25` cutoff is largely driven by higher senior base churn rates. Dropping `SeniorCitizen` changed 5×3 CV PR-AUC by `+0.0005` (within CV noise) because correlated proxies remain.

## Known Weaknesses & Monitoring Plan
- **Weaknesses:** Single static public dataset; no time-based validation; unvalidated offer economics; moderate 200-bootstrap segment stability (`mean ARI 0.6984`, late segments `12.5%`); correlated predictors (`tenure`, `TotalCharges`, `MonthlyCharges`) limit single-feature SHAP attribution.
- **With real production data:** Replace static split with rolling time-based backtests; track Population Stability Index (PSI) on top drivers (`Contract`, `tenure`, `InternetService`) and calibration slope/Brier on realized outcomes; run randomized A/B retention pilots to estimate true incremental uplift (`offer_success` per segment) and re-optimize targeting thresholds on measured net ROI.
