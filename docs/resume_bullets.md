# Resume Bullets & GitHub Metadata

All numbers below trace to `reports/claims_ledger.md`.

---

## Data Scientist (Fresher)

- Built RetainIQ, an end-to-end telecom churn model on 7,032 IBM Telco customers (Python, scikit-learn, XGBoost); used repeated 5x3 cross-validation with all choices frozen before a single test evaluation (PR-AUC 0.658, 95% CI 0.610-0.707; ROC-AUC 0.842).
- Selected the decision threshold from an expected-profit analysis on out-of-fold predictions (illustrative cost assumptions), raising test recall from 53% to 82% at 49% precision; simulated profit of $23,890 on 1,407 test customers vs. $0 for no outreach.
- Added SHAP explanations aggregated to the 19 original features, subgroup error-rate checks with bootstrap CIs, a two-page Streamlit app, and GitHub Actions CI with a reproducibility check.

---

## Data Analyst (Fresher)

- Analysed 7,032 telecom customers in Python and SQL (CTEs, window functions): month-to-month contracts churn at 42.7% vs. 2.8% on two-year, and electronic-check payers at 45.3% vs. 15.3% for credit-card autopay.
- Built a retention-targeting simulation: the top 20% of customers by risk hold 49% of held-out churners (2.4x lift); under stated illustrative assumptions, simulated profit is $23,890 on the test set, tested across 210 cost scenarios.
- Created a Streamlit portfolio page (CSV upload, validation, risk tiers, export) and a one-page insights summary for a retention manager.

---

## Notes for Interviews

- **Model equivalence vs. threshold effect:** Tuned XGBoost (`0.6710 ± 0.0128`), Random Forest (`0.6667 ± 0.0158`), and Logistic Regression (`0.6628 ± 0.0163`) were statistically indistinguishable in 5x3 CV PR-AUC, so the recall gain (`53%` to `82%`) comes from the profit-based `0.25` decision threshold rather than from the XGBoost model family.
- **Precision-recall trade-off & accuracy:** Raising recall (`53%` -> `82%`) lowers precision (`65%` at `0.50` vs. `49%` at `0.25`), and test accuracy at `0.25` (`0.7235`) sits below the majority-class baseline (`0.7342`) by design because outreach targets expected retention value under asymmetric costs.
- **Simulated economics:** All dollar figures (`$23,890` test profit vs. `$0` for no outreach and `-$3,030` for blanket outreach) are simulations under illustrative assumptions (`$600` retained value, `$50` offer cost, `30%` save rate), not measured campaign savings.
- **Segment stability:** The 5 at-risk decision-tree segments are a descriptive planning aid with moderate 200-bootstrap stability (`mean ARI 0.6984`, late-tenure rules recurring in `12.5%` of resamples), not fixed operational rules.

---

## Alternative One-Line Project Summary

Built an end-to-end telecom churn prediction and retention decision app designed to avoid leakage (`PR-AUC 0.658`, recall `82%` at a profit-selected `0.25` threshold, `$23,890` simulated test profit under illustrative assumptions vs. `$0` for no outreach) with aggregated SHAP explanations, SQL revenue-at-risk analysis, and CI-verified reproducibility.

---

## GitHub Repo "About" & Topic Tags

- **About description:** Telecom churn prediction designed to avoid leakage, cost-sensitive thresholding, aggregated SHAP explainability, SQL revenue analysis, and a multi-page Streamlit decision app.
- **Topic tags:** `machine-learning` `churn-prediction` `xgboost` `shap` `scikit-learn` `streamlit` `data-science` `data-analytics` `sql`
