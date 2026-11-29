# Resume Bullets & GitHub Metadata

All numbers below match `reports/claims_ledger.md` and `reports/metrics.json`.

---

## Data Scientist (Fresher) — 3 Bullets

- **Built RetainIQ**, an end-to-end telecom churn prediction system on `7,032` cleaned IBM Telco records (`5,625` train / `1,407` locked test), evaluating 3 model families (`Logistic Regression`, `Random Forest`, `XGBoost`), 5 candidate domain features, and `SMOTE`/class-weight resampling inside leak-free 5×3 repeated stratified CV (`PR-AUC` primary) before freezing choices (`d018447`) and achieving **test `PR-AUC 0.6580` (`[0.6097, 0.7070]`) and `ROC-AUC 0.8417` (`[0.8201, 0.8621]`)**, deployed as a multi-page Streamlit app.
- **Formulated cost-sensitive decision thresholding** on out-of-fold probabilities (`Brier 0.13326` uncalibrated log-loss `XGBoost`), selecting `0.25` on the flat expected-profit plateau to lift held-out recall from `53.21%` (at `0.50`) to **`82.35%` (`[78.70%, 86.20%]`)**, yielding **`$23,890`** simulated expected profit under illustrative assumptions (`49.14%` of oracle vs. `-$3,030` contact-all), surfaced interactively with a break-even threshold toggle.
- **Implemented aggregated SHAP explainability and descriptive fairness diagnostics**, summing one-hot `TreeExplainer` values back to 19 raw features in log-odds units (`Spearman rho = 0.8807` vs. Logistic Regression; `rho = 0.8333` vs. 20-repeat permutation importance) and auditing `gender`/`SeniorCitizen` group rates with 1,000-bootstrap CIs, packaged with `pytest` (`30` tests), `ruff`, `train.py --check`, and GitHub Actions CI.

---

## Data Analyst (Fresher) — 3 Bullets

- **Analyzed `7,032` telecom subscriber records in Python and SQL (`sqlite3`)** using `GROUP BY`, CTEs, and window functions (`RANK() OVER`), quantifying **`42.71%`** churn on month-to-month contracts (vs. `2.85%` two-year), **`45.29%`** on electronic check, and **`$100,482/month`** in churned recurring revenue concentrated in month-to-month fiber accounts, validated via automated pandas cross-checks.
- **Evaluated retention targeting economics and sensitivity across `210` cost/success/value scenarios** using decile lift and cumulative gains (`top 20%` risk captures **`48.9%`** of held-out churners at `2.44x` cumulative lift), showing targeted outreach generates **`$23,890`** simulated expected profit under illustrative assumptions (`$600` value, `$50` cost, `30%` save rate) vs. **`-$3,030`** blanket outreach and beats both naive baselines in **`127 / 210`** scenarios.
- **Segmented `2,391` training at-risk customers into 5 interpretable profiles** (highlighting `Early High-Bill Fiber <9 mo` at `74.5%` train / `67.7%` test churn) with a `200`-bootstrap stability audit (`mean ARI 0.6984`) and built a self-serve **Customer Portfolio** Streamlit batch scorer with input schema checks, OOF-decile priority tiers, CSV export, and executive `insights.md` reporting.

---

## Alternative One-Line Project Summary

Built an end-to-end, leak-free telecom churn prediction and retention decision app (`XGBoost`, `PR-AUC 0.6580`, `82.35%` recall at a profit-selected `0.25` threshold, `$23,890` simulated test profit under illustrative assumptions) with aggregated SHAP explanations, SQL revenue-at-risk analysis, and CI-verified reproducibility.

---

## GitHub Repo "About" & Topic Tags

- **About description:** Leak-free telecom churn prediction, cost-sensitive thresholding, aggregated SHAP explainability, SQL revenue analysis, and a multi-page Streamlit decision app.
- **Topic tags:** `machine-learning` `churn-prediction` `xgboost` `shap` `scikit-learn` `streamlit` `data-science` `data-analytics` `sql` `mlops`
