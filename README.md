# RetainIQ — Telecom Customer Churn Prediction & Retention Analytics

[![CI](https://github.com/Nilesh-MV/RetainIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/Nilesh-MV/RetainIQ/actions/workflows/ci.yml)

🔗 **Live Demo:** [Launch RetainIQ](https://retainiq-upgrade.streamlit.app/)

RetainIQ predicts telecom customer churn (`7,032` cleaned records, `26.58%` churn) to prioritize retention offers using a locked-test pipeline designed to avoid leakage (split upfront, with preprocessing, resampling, calibration, and feature selection inside CV folds) and a multi-page Streamlit app.
A shallow regularized XGBoost pipeline frozen before test evaluation achieves **PR-AUC `0.6580`** (95% CI `[0.6097, 0.7070]`) and **ROC-AUC `0.8417`** (`[0.8201, 0.8621]`) on the held-out test set (`n=1,407`); pairing scores with a profit-selected `0.25` threshold raises test recall from `0.5321` (at `0.50`) to **`0.8235`** (`[0.7870, 0.8620]`), a threshold effect rather than a model-family advantage.
Under **illustrative** economics (`$600` retained value, `$50` offer cost, `30%` success), targeting at `0.25` simulates **`$23,890`** test profit (**`49.14%`** of the `$48,620` oracle) vs. **`$0`** for no outreach and **`-$3,030`** for contacting everyone.

> Every metric and dollar figure in this README is traced in [reports/claims_ledger.md](reports/claims_ledger.md) and verified by [tests/test_readme_numbers.py](tests/test_readme_numbers.py).

---

## Architecture

```mermaid
flowchart LR
    A["Raw IBM Telco CSV (7,043 rows)"] --> B["retainiq.data.load_and_clean & split_data (5,625 train / 1,407 test)"]
    B --> C["5x3 Repeated Stratified CV & OOF Diagnostics (notebooks/05_modelling.ipynb)"]
    C --> D["Frozen Choices (reports/frozen.json, commit d018447)"]
    D --> E["Single-Run Test Evaluation (scripts/evaluate_test.py -> reports/metrics.json)"]
    D --> F["Reproducible Build (scripts/train.py -> final_model.pkl, model_meta.json, tier_cutoffs.json)"]
    F --> G["Streamlit App: Single Customer + Customer Portfolio (app/app.py & pages/)"]
    B --> G
```

---

## Key Results

All CV standard deviations below come from overlapping 5×3 repeated folds and are a rough caution, not a formal significance test.

| Stage / Model | Split | Threshold | PR-AUC | ROC-AUC | Recall | Precision | F1 | Brier | Accuracy (Maj: 0.7342) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (`most_frequent`) | 5×3 Train CV | 0.50 | 0.2658 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | — | 0.7342 |
| Baseline Logistic Regression | 5×3 Train CV | 0.50 | 0.6627 ± 0.0164 | 0.8472 ± 0.0079 | 0.5478 | 0.6552 | 0.5963 | 0.1348 | 0.8031 |
| Tuned Logistic Regression | 5×3 Train CV | 0.50 | 0.6628 ± 0.0163 | 0.8472 ± 0.0079 | — | — | — | 0.1348 | — |
| Tuned Random Forest | 5×3 Train CV | 0.50 | 0.6667 ± 0.0158 | 0.8484 ± 0.0064 | — | — | — | 0.1341 | — |
| Tuned XGBoost (chosen) | 5×3 Train CV | 0.50 | 0.6710 ± 0.0128 | 0.8508 ± 0.0066 | 0.5342 | 0.6701 | 0.5941 | 0.1330 | 0.8062 |
| Train OOF Diagnostics | 5-fold OOF | 0.25 | 0.6661 | 0.8502 | 0.8241 | 0.5153 | — | 0.13326 | — |
| **Frozen XGBoost (Held-Out Test)** | **Test (`n=1,407`)** | **0.25** | **0.6580 [0.6097, 0.7070]** | **0.8417 [0.8201, 0.8621]** | **0.8235 [0.7870, 0.8620]** | **0.4881** | **0.6129** | **0.13731** | **0.7235** |
| Frozen XGBoost (reference @ `0.50`) | Test (`n=1,407`) | 0.50 | 0.6580 | 0.8417 | 0.5321 | 0.6482 | 0.5844 | 0.13731 | 0.7989 |

- **Accuracy below majority class by design:** Accuracy at the `0.25` threshold (`0.7235`) is below the majority-class accuracy (`0.7342`) by design, because the threshold targets expected retention profit and recall (`0.8235`, catching `308 / 374` churners) rather than raw accuracy—so accuracy is not the headline metric.
- **Model families:** Tuned LR (`0.6628`), RF (`0.6667`), and XGBoost (`0.6710`) lie within one CV standard deviation (`~0.013–0.016`) and are not statistically distinguishable; XGBoost was frozen as CV-best by a small margin and never changed after test evaluation.

<details>
<summary>Pre-upgrade reference (test-set based, uncalibrated, default 0.50 threshold)</summary>

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 80.31% | 64.74% | 56.95% | 60.60% | 83.62% | 84.59% |
| Random Forest | 77.26% | 56.14% | 66.04% | 60.69% | 82.08% | 83.00% |
| XGBoost | 78.18% | 60.50% | 51.60% | 55.70% | 82.48% | 84.26% |

</details>

---

## What I Tried That Did Not Help

From `reports/experiments.csv` and OOF diagnostics on the `5,625`-row training split:
- **Five domain features:** Adding `tenure_band` (`+0.0036`), `average_monthly_spend` (`+0.0003`), `internet_without_security_support` (`+0.0002`), `addon_count` (`-0.0001`), `contract_payment_interaction` (`-0.0001`), or all five together (`+0.0046`) produced CV PR-AUC changes smaller than the CV std (`~0.014–0.016`), so all were excluded (`no clear gain`).
- **Imbalance resampling:** Neither `class_weight="balanced"` (`PR-AUC 0.6616`) nor in-pipeline `SMOTE` (`PR-AUC 0.6613`) improved ranking over `none` (`0.6627`); both merely shifted scores upward.
- **Post-hoc calibration:** `CalibratedClassifierCV` (`sigmoid` OOF Brier `0.13463`, `isotonic` `0.13328`) did not improve on uncalibrated log-loss XGBoost (`0.13326`), so `none` was retained.
- **Model family spread:** Tuned LR, RF, and XGBoost were statistically indistinguishable in CV PR-AUC (`0.6628` to `0.6710`, spread `< 1` CV std).

---

## Business Impact (Illustrative Economics)

> **Illustrative assumptions:** Figures use `retained_value = $600`, `offer_cost = $50`, and `offer_success = 30%` (`src/retainiq/config.py`). They assume every contacted churner would otherwise leave and every successful offer retains `$600`, while contacting a non-churner costs `$50`.

| Strategy | Train OOF (`n=5,625`, Design) | Locked Test (`n=1,407`, Report-Only) |
|---|---:|---:|
| Contact no one | `$0` | `$0` |
| Contact everyone | `-$12,150` | `-$3,030` |
| **Model at frozen threshold (`0.25`)** | **`$102,210` (`42.51%` contacted)** | **`$23,890` (`44.85%` contacted)** |
| Oracle (true churners only) | `$194,350` | `$48,620` |
| **Model % of Oracle profit** | **52.59%** | **49.14%** |

- **Lift & cumulative gain (`reports/decile_table.csv`):** The top 20% of customers by predicted risk capture **50.8%** of churners on training OOF (`2.54x` cumulative lift) and **48.9%** on the locked test set (`2.44x` cumulative lift).
- **Sensitivity (`reports/sensitivity_grid.csv`):** Across 210 cost/success/value combinations at the unchanged `0.25` cutoff, targeting beats both naive baselines in **127 of 210** scenarios (break-even `0.089–0.480`). It becomes worse than contacting no one (`78` scenarios) when offer costs are high relative to retention gain (e.g., at `$600` value when a `$50` offer converts `<= 15%` or a `$100` offer converts `<= 30%`), and worse than contacting everyone (`5` scenarios) only for cheap, high-conversion offers (`$25`, `40%–50%` success).
- **At-risk segments (`reports/segments.csv`):** Among customers flagged at `prob >= 0.25` (`2,391` train OOF, `631` test), a shallow decision tree (`max_depth=3, min_samples_leaf=350`) was chosen over KMeans (`k=5`, silhouette `0.2243`) for interpretability. The tree splits strictly on `tenure <= 21.5`, `InternetService == Fiber optic`, `tenure <= 8.5`, and `TotalCharges <= $3,273.68`—with **no `Contract` or `MonthlyCharges` rule condition** (segments are mostly month-to-month in practice, ranging from `99.7%` for `<9 mo` Fiber to `76.8%` for `>21 mo` high total spend). Notably, `100%` (`729 / 729`) of all `Fiber optic` customers with `tenure < 9` (`727` MTM + `2` One-year; `72.98%` churn) are flagged at `>= 0.25`. Its 200-bootstrap stability is **moderate** (mean ARI `0.6984`; root split on `tenure` in `86.0%` of resamples, but exact cutoffs and the two later segments appeared in only `12.5%` of resamples), so these segments are a **descriptive aid, not fixed rules**, and test segments (`94–170` rows) should not be over-interpreted below ~5 pp. All actions are unvalidated hypotheses.

| Segment & Exact Rule (within `prob >= 0.25`) | Train Size (Churn %, Profit/Cust) | Test Size (Churn %, Profit/Cust) | Below Break-Even (`27.8%`) | Suggested Action (Unvalidated Hypothesis) |
|---|---:|---:|:---:|---|
| `Early Fiber (<9 mo)` (`tenure <= 8 & Fiber optic`, `99.7%` MTM) | 565 (74.5%, $84.12) | 164 (67.7%, $71.83) | No | Priority 90-day onboarding check and security/support bundle or intro credit |
| `Mid-Early Fiber (9–21 mo)` (`9 <= tenure <= 21 & Fiber optic`, `97.7%` MTM) | 420 (55.2%, $49.43) | 99 (53.5%, $46.36) | No | 1-year contract upgrade incentive paired with autopay discount |
| `Early Non-Fiber / DSL (<=21 mo)` (`tenure <= 21 & non-Fiber`, `99.1%` MTM) | 635 (44.1%, $29.37) | 170 (40.6%, $23.06) | No | Low-cost digital onboarding and annual-plan loyalty nudge |
| `Mid-Tenure Moderate Spend (>21 mo)` (`tenure > 21 & TotalCharges <= $3,274`, `96.2%` MTM) | 350 (42.9%, $27.14) | 94 (46.8%, $34.26) | No | 1-year loyalty rate lock before competitive renewal |
| `Tenured High-Spend (>21 mo)` (`tenure > 21 & TotalCharges > $3,274`, `76.8%` MTM) | 421 (35.4%, $13.71) | 104 (29.8%, $3.65) | No | Concierge bill review and VIP multi-year contract step-down offer |

![Profit vs Share Contacted](reports/figures/profit_vs_share_contacted.png)
![Lift and Gain](reports/figures/lift_and_gain.png)
![Sensitivity Heatmap](reports/figures/sensitivity_heatmap.png)
![At-Risk Segments](reports/figures/at_risk_segments.png)

---

## Streamlit App Preview

| Single-Customer Risk & Local SHAP | Customer Portfolio Batch Scoring |
|---|---|
| ![Prediction Result](screenshots/dashboard_prediction_result.png) | ![Customer Portfolio](screenshots/dashboard_customer_portfolio.png) |
| ![What-If Tenure](screenshots/dashboard_what_if_analysis.png) | ![Model Health](screenshots/dashboard_model_performance.png) |

---

## Explainability & Fairness Summary

- **Global drivers (`src/retainiq/explain.py`, `notebooks/07_explainability.ipynb`):** Aggregated TreeExplainer SHAP values (log-odds units, held-out test) rank `Contract` (`0.5840`), `tenure` (`0.4778`), and `InternetService` (`0.4134`) as the top three model drivers. Rankings correlate strongly with a training-fit Logistic Regression (`Spearman rho = 0.8807`, `8/10` top-10 overlap) and test permutation PR-AUC drop (`Spearman rho = 0.8333`).
- **SHAP caveats:** Values explain the model rather than causality, and correlated features (`tenure`, `TotalCharges`, `MonthlyCharges`, `InternetService`) share importance.
- **Descriptive group diagnostics (`reports/fairness_table.csv`):** These metrics describe model behavior at `0.25` and **do not establish fairness or unfairness**. Senior customers (`SeniorCitizen=1`, an age proxy) are flagged more often (`71.6%` test vs `39.6%` non-seniors) with higher FPR (`56.6% [48.2%, 65.2%]` vs `27.4% [24.7%, 30.1%]`) and higher recall (`92.7%` vs `78.8%`); within-group mean predicted risk matches actual churn (`41.4%` vs `41.4%` test), so the gap is largely base-rate driven. `gender` shows no detectable difference (`ΔRecall = +5.35 pp [-2.23, +13.05]`, `ΔFPR = +0.18 pp [-5.74, +5.69]`), though CIs are wide. Dropping `SeniorCitizen` on CV changed PR-AUC by `+0.0005` (within noise) while proxies remain; any operational use of age-related attributes requires legal and ethical review.

| Split | Attribute | Group | n | Actual Churn | Flagged | Recall [95% CI] | FPR [95% CI] | Mean Pred |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Train OOF | `gender` | Female | 2,802 | 26.8% | 42.8% | 82.7% [80.0%, 85.5%] | 28.2% [26.4%, 30.1%] | 26.8% |
| Train OOF | `gender` | Male | 2,823 | 26.3% | 42.2% | 82.1% [79.3%, 84.6%] | 28.0% [26.0%, 29.9%] | 26.4% |
| Train OOF | `SeniorCitizen` | 0 | 4,715 | 23.7% | 37.7% | 79.5% [77.1%, 81.8%] | 24.7% [23.2%, 26.1%] | 23.9% |
| Train OOF | `SeniorCitizen` | 1 | 910 | 41.8% | 67.7% | 91.1% [88.0%, 93.7%] | 50.9% [46.4%, 55.3%] | 40.9% |
| Locked Test | `gender` | Female | 681 | 27.5% | 44.5% | 79.7% [73.9%, 85.4%] | 31.2% [27.0%, 35.5%] | 28.1% |
| Locked Test | `gender` | Male | 726 | 25.8% | 45.2% | 85.0% [79.8%, 89.9%] | 31.4% [27.3%, 35.4%] | 26.5% |
| Locked Test | `SeniorCitizen` | 0 | 1,175 | 23.7% | 39.6% | 78.8% [73.7%, 83.6%] | 27.4% [24.7%, 30.1%] | 24.5% |
| Locked Test | `SeniorCitizen` | 1 | 232 | 41.4% | 71.6% | 92.7% [86.9%, 97.0%] | 56.6% [48.2%, 65.2%] | 41.4% |

![Global SHAP Importance](reports/figures/shap_global_importance.png)
![Fairness Group Metrics](reports/figures/fairness_group_metrics.png)

---

## Methodology Safeguards

- **Stratified split (`src/retainiq/data.py`):** One 80/20 stratified split (`seed=42`) producing `5,625` training and `1,407` test rows (`26.58%` churn in both).
- **Locked test set (commit proof):** `reports/frozen.json` was committed alone in `d018447` (*Freeze modelling choices before test evaluation*) **before** `reports/metrics.json` existed (`4f180f3`, *Step 1D: evaluate frozen model on test split once and update README*).
- **Frozen-file integrity:** [reports/integrity.json](reports/integrity.json) records the exact SHA-256 hashes of `reports/frozen.json` and `reports/metrics.json` from commit `4f180f3`, enforced in CI by [tests/test_frozen_integrity.py](tests/test_frozen_integrity.py). Re-running `notebooks/05_modelling.ipynb` writes only to `reports/frozen_candidate.json` so it can never overwrite the frozen file; any intentional change to `reports/frozen.json` or `reports/metrics.json` requires a new commit that updates `reports/integrity.json` and explains why.
- **Leakage safeguards:** `FunctionTransformer`, `ColumnTransformer` (`OneHotEncoder`, `StandardScaler`), `SMOTE`, and `CalibratedClassifierCV` are executed strictly inside CV folds.
- **Reproducibility check:** `python scripts/train.py --check` rebuilds `models/final_model.pkl` (`0.453 MB`), `models/model_meta.json`, and `reports/tier_cutoffs.json` from `reports/frozen.json` and verifies test metrics match `reports/metrics.json` within `1e-4`.

---

## Known Limitations

- **Single public dataset:** Static snapshot with no calendar time dimension, temporal drift split, or real retention campaign outcomes.
- **Illustrative offer economics:** `$600` retained value, `$50` cost, and `30%` success are assumptions; profit calculations assume contacted churners would otherwise leave and retained value is uniform.
- **No tenure-0 training examples:** `11` rows with blank `TotalCharges` (all `tenure == 0`) are removed during cleaning; the app starts single-customer tenure at `1` and warns on `tenure == 0` batch rows.
- **Moderate segment & tier bounds:** Decision-tree segments (`mean ARI 0.6984`) and OOF-decile tier cutoffs (`0.1789`, `0.5169`) are descriptive aids derived from OOF scores, not causal or permanently fixed rules.
- **Correlated features & age proxy:** Multicollinearity among `tenure`, `TotalCharges`, and `MonthlyCharges` limits single-feature SHAP/permutation attribution; `SeniorCitizen` is an age proxy requiring legal/ethical review before operational deployment.
- **Model family margin:** Tuned XGBoost (`0.6710 ± 0.0128`) is not statistically distinct from tuned Logistic Regression (`0.6628 ± 0.0163`).

---

## Data Attribution

Uses the public **IBM Telco Customer Churn** sample dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`, originally published as an IBM Cognos Analytics sample and redistributed on Kaggle). Check the source's terms before commercial redistribution or deployment.

---

## ⚙️ Installation & Setup

Requires **Python 3.12+**.

```bash
# Clone the repository
git clone https://github.com/Nilesh-MV/RetainIQ.git
cd RetainIQ

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# Install pinned dependencies and the editable retainiq package (-e .)
pip install -r requirements.txt
```

---

## ▶️ Reproducing, Testing & Running the App

```bash
# 1. Rebuild models/final_model.pkl, models/model_meta.json, and reports/tier_cutoffs.json
#    and verify test metrics match reports/metrics.json within 1e-4:
python scripts/train.py --check

# (Reference only: scripts/evaluate_test.py was the single-run script that produced reports/metrics.json)

# 2. Run linter and full test suite (includes single-customer, portfolio page, and README-numbers checks):
ruff check --select E,F .
pytest -v

# 3. Launch the multi-page Streamlit app (single customer + Customer Portfolio batch page):
streamlit run app/app.py
```

> **Deployment note (Streamlit Community Cloud):** `requirements.txt` pins `scikit-learn==1.9.0`, `xgboost==3.4.1`, `shap==0.54.1`, `pandas==3.1.1`, `numpy==2.5.5`, `streamlit==1.67.0`, and `imbalanced-learn==0.14.2`, and ends with `-e .` so `import retainiq` works without `sys.path` hacks. At startup, both app pages compare installed `scikit-learn`, `xgboost`, `numpy`, and `shap` versions and the `reports/frozen.json` hash against `models/model_meta.json` (ignoring Python version differences) and display a non-crashing warning if the runtime differs.

---

## 📂 Project Structure

```text
RetainIQ/
├── app/
│   ├── app.py
│   └── pages/1_Customer_Portfolio.py
├── data/
│   ├── README.md
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── docs/
├── models/
│   ├── final_model.pkl
│   └── model_meta.json
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_shap.ipynb
│   ├── 05_modelling.ipynb
│   ├── 06_business_impact.ipynb
│   ├── 07_explainability.ipynb
│   └── 08_sql_analysis.ipynb
├── reports/
│   ├── business_impact.json
│   ├── claims_ledger.md
│   ├── decile_table.csv
│   ├── experiments.csv
│   ├── fairness_attribute_sensitivity.csv
│   ├── fairness_table.csv
│   ├── frozen.json
│   ├── insights.md
│   ├── integrity.json
│   ├── metrics.json
│   ├── model_card.md
│   ├── oof_predictions.csv
│   ├── segments.csv
│   ├── sensitivity_grid.csv
│   ├── tier_cutoffs.json
│   └── figures/
├── screenshots/
├── scripts/
│   ├── evaluate_test.py
│   └── train.py
├── src/retainiq/
│   ├── config.py
│   ├── data.py
│   ├── explain.py
│   ├── features.py
│   ├── modeling.py
│   ├── schema.py
│   └── scoring.py
├── tests/
├── LICENSE
└── .github/workflows/ci.yml
```
