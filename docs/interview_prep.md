# RetainIQ Interview Prep (20 Grounded Q&As)

Every answer below is strictly grounded in what was implemented, measured, and documented in `reports/` and `src/retainiq/`.

---

### 1. Why choose XGBoost when Logistic Regression had statistically similar CV scores?
In 5×3 repeated CV, tuned Logistic Regression (`0.6628 ± 0.0163`), Random Forest (`0.6667 ± 0.0158`), and XGBoost (`0.6710 ± 0.0128`) all fell within one CV standard deviation (`~0.013–0.016`), so they are **not statistically distinguishable**. We froze XGBoost because it led by a small margin on CV PR-AUC, ROC-AUC (`0.8508` vs `0.8472`), and Brier (`0.1330` vs `0.1348`) while staying compact (`0.453 MB` at `max_depth=3`), and we never switched after seeing test results. We explicitly document LR as an equally competitive, simpler baseline (`Spearman rho = 0.8807` in feature rankings).

### 2. Why did none of your 5 engineered features improve the model?
Testing each feature one-at-a-time (`tenure_band`, `addon_count`, `average_monthly_spend`, `internet_without_security_support`, `contract_payment_interaction`, and all 5 together) produced CV PR-AUC deltas between `-0.0001` and `+0.0046`, all smaller than the CV fold std (`~0.014–0.016`). On a 5,625-row tabular dataset with 19 clean columns, linear and tree models already capture most of those interactions (`Contract × InternetService` or `TotalCharges / tenure`), so excluding features that showed no clear gain kept the pipeline simpler and avoided overfitting.

### 3. Why prioritize recall over accuracy, and why is test accuracy (0.7235) below the majority-class baseline (0.7342)?
Under `26.58%` churn and asymmetric costs (`$50` offer cost vs. `$180` expected saved value = `0.30 * $600`), missing a churner (`FN`) forfeits `$130` net expected gain while a false alarm (`FP`) costs `$50`. At the profit-selected `0.25` threshold, recall rises from `53.21%` (at `0.50`) to **`82.35%`** (`308 / 374` churners caught), simulating `$23,890` illustrative expected profit vs. `$0` for no outreach and `-$3,030` for contacting everyone—even though flagging `44.85%` of customers lowers raw accuracy to `0.7235`. Accuracy is misleading under cost asymmetry and class imbalance, so PR-AUC and expected profit are the primary metrics.

### 4. Why freeze threshold `0.25` instead of the theoretical break-even `0.2778`?
Theoretical break-even (`50 / (0.30 * 600) = 0.2778`) assumes perfectly calibrated probabilities and exact linear economics. On the training OOF expected-profit curve (`reports/figures/profit_curve_oof.png`), expected profit forms a flat plateau from `0.22` to `0.27` (`$101,790–$102,800`). We froze `0.25` in the middle of that plateau rather than chasing the `0.24` point peak (`$102,800`), and the Streamlit app lets users toggle between `0.25` and their live break-even cutoff.

### 5. Why did you keep uncalibrated XGBoost instead of `CalibratedClassifierCV`?
We compared `none`, `sigmoid`, and `isotonic` inside 5-fold training OOF (`reports/oof_predictions.csv`). Uncalibrated log-loss XGBoost (`eval_metric="logloss"`, shallow `max_depth=3`, `learning_rate=0.02`, `reg_lambda=5.0`) achieved the lowest OOF Brier score (`0.13326`) vs. `isotonic` (`0.13328`) and `sigmoid` (`0.13463`). Adding post-hoc calibration gave zero gain and extra complexity, so we kept `none` and confirmed a held-out test Brier score of `0.13731`.

### 6. How did you prevent data leakage?
1. `split_data()` locked away the 20% test set (`1,407` rows) upfront.
2. All preprocessing (`OneHotEncoder`, `StandardScaler`), `SMOTE` (via `imblearn.pipeline.Pipeline`), hyperparameter tuning (`RandomizedSearchCV`), and calibration comparisons ran strictly inside CV folds on the `5,625` training rows.
3. Priority tier cutoffs (`0.1789`, `0.5169`) and segments were derived solely from training OOF scores, never the test set.

### 7. How do we know you didn't tune or select choices on the test set?
Git history proves it: `reports/frozen.json` (model, hyperparameters, features, threshold) was committed by itself in commit `d018447` (*Freeze modelling choices before test evaluation*) **before** `scripts/evaluate_test.py` ever ran to create `reports/metrics.json` in commit `4f180f3`. Additionally, `python scripts/train.py --check` reproduces the exact test metrics within `1e-4` from `frozen.json` alone.

### 8. How stable are your at-risk segments, and why use the decision tree instead of KMeans?
We ran 200 bootstrap resamples on the `2,391` at-risk training rows. The shallow decision tree (`max_depth=3, min_samples_leaf=350`) had **moderate** stability (`mean ARI = 0.6984 ± 0.1329`): the root split on `tenure` appeared in `86.0%` of resamples, while the two later-tenure segments (`TotalCharges` split) appeared in only `12.5%` of resamples. KMeans (`k=5`) had higher bootstrap assignment ARI (`0.9656`) but weak geometric separation (`silhouette = 0.2243`) and opaque rules. We chose the tree strictly as a **descriptive planning aid** (not fixed rules) because it gives transparent profiles.

### 9. Explain the `SeniorCitizen` fairness finding and what you would do about it.
At threshold `0.25` on the test set, `SeniorCitizen=1` (`n=232`) is flagged at `71.6%` vs `39.6%` for non-seniors, with higher recall (`92.7%` vs `78.8%`) and much higher FPR (`56.6% [48.2%, 65.2%]` vs `27.4% [24.7%, 30.1%]`). Within each group, mean predicted risk matches actual churn (`41.4%` vs `41.4%`), so the FPR gap at a single `0.25` cutoff is driven mainly by seniors' higher historical churn rate (`41.4%` vs `23.7%`). Dropping `SeniorCitizen` barely changed CV PR-AUC (`+0.0005`, within noise) because correlated proxies remain. Operationally, I would seek legal/ethics review on age proxies, test non-punitive retention offers (since false positives receive a goodwill offer, not a penalty), and track group error rates continuously.

### 10. What changes when you get real retention campaign data?
With real data, we would replace the static snapshot with a temporal train/validation/test split, substitute actual customer LTV and offer cost per tier for our illustrative `$600`/`$50`/`30%` assumptions, and run a randomized A/B test (treatment vs. holdout control) to model **incremental uplift** (`P(retain | offer) - P(retain | no offer)`) rather than raw churn risk—avoiding wasted spend on "sure things" or "lost causes."

### 11. How would you monitor data drift and model performance in production?
1. Track feature drift via Population Stability Index (PSI) on top drivers (`Contract`, `tenure`, `InternetService`, `MonthlyCharges`) and predicted-score distribution shifts against the training OOF deciles (`reports/tier_cutoffs.json`).
2. Monitor realized churn labels with a 30/60/90-day lag for calibration drift (Brier score, predicted-vs-observed rate per decile) and PR-AUC.
3. Retain our startup metadata check (`models/model_meta.json`) to catch library or config drift before serving.

### 12. What would you do differently if starting over?
I would start with a locked train/test split and a single `src/` package on day one (avoiding the pre-upgrade test-set model comparison), collect or simulate campaign-level cost sensitivity before tuning hyperparameters, and look for longitudinal billing snapshots rather than a single static CSV.

### 13. Why use PR-AUC (`average_precision`) as your primary metric instead of ROC-AUC or accuracy?
At `26.58%` churn, ROC-AUC can look optimistic because the true-negative rate denominator is large (`5,163` non-churners). PR-AUC directly evaluates precision vs. recall on the minority churn class (`0.6580` vs. `0.2658` no-skill baseline), aligning closely with retention targeting ROI.

### 14. Why did `SMOTE` and `class_weight="balanced"` not improve PR-AUC?
Both methods reweight or oversample the minority class in training folds, shifting predicted probabilities upward (boosting recall at the arbitrary `0.50` threshold from `0.55` to `~0.80`) without improving rank ordering (`PR-AUC 0.6613–0.6616` vs `0.6627`). Worse, they distort probability calibration, whereas tuning the decision threshold on well-calibrated probabilities achieves higher recall cleanly.

### 15. How do your local SHAP explanations work and how did you verify them?
`src/retainiq/explain.py` runs `shap.TreeExplainer` on the transformed features in **log-odds** space and sums one-hot dummy contributions back to each of the 19 original columns (e.g., summing `Contract_One year` and `Contract_Two year` into `Contract`). Unit tests verify exact additivity (`base_value + sum(shap)` reproduces the XGBoost margin and `sigmoid(margin)` matches `predict_proba` within `1e-5`).

### 16. Why did `TotalCharges` rank #3 in Logistic Regression SHAP (`0.5871`) vs. #6 in XGBoost (`0.1726`)?
`tenure`, `TotalCharges` ($\approx \text{tenure} \times \text{MonthlyCharges}$), and `MonthlyCharges` are strongly collinear. Linear models split weights across correlated features differently than depth-3 trees, which explains why individual feature rankings must be read cautiously even though overall rankings agree strongly (`Spearman rho = 0.8807`; `rho = 0.8333` vs. permutation importance).

### 17. How do you handle `tenure == 0` customers across training and production?
The `11` raw rows with blank `TotalCharges` are all `tenure == 0` and are dropped during canonical cleaning (`load_and_clean()`), so the model has no zero-tenure training examples. In `features.py` (`add_average_monthly_spend`), `tenure == 0` falls back to `MonthlyCharges` to avoid division by zero; the single-customer app starts tenure at `1`, and `schema.py` allows `tenure == 0` in batch CSV uploads while emitting an explicit extrapolation warning.

### 18. Why derive priority tiers (`0.1789`, `0.5169`) from OOF deciles instead of 30%/60% cutoffs?
Fixed `30%/60%` bands are arbitrary and ignore score distribution. Defining `Low < 50th OOF percentile (0.1789)`, `Medium 50th–80th (0.1789–0.5169)`, and `High >= 80th (0.5169, top 20% capturing 50.8% of OOF churners)` anchors tiers to empirical risk deciles saved in `reports/tier_cutoffs.json` and ensures every flagged customer (`>= 0.25`) is at least `Medium` priority.

### 19. What did your SQL analysis reveal that a pure ML metric misses?
Loading the cleaned data and OOF scores into SQLite (`notebooks/08_sql_analysis.ipynb`) linked churn risk to dollar exposure: month-to-month fiber accounts represent **`$100,482.00/month`** in churned recurring revenue (**`72.22%`** of the `$139,130.85/month` total churned monthly charges across `1,869` churners; `1,162` churners), `Electronic check` ranks #1 highest churn inside every contract type (`RANK()` window query), and the top `High` risk tier (`1,126` OOF customers) accounts for **`24.24%` (`$88,617.95`)** of total OOF monthly billing—cross-checked against pandas.

### 20. How do you ensure the deployed app and codebase stay reproducible?
`src/retainiq/` is the single source of truth for cleaning, splitting, schema validation, scoring, and SHAP. `requirements.txt` pins exact package versions (`scikit-learn==1.9.0`, `xgboost==3.4.1`, `shap==0.54.1`) with `-e .`, `models/model_meta.json` checks runtime library versions and the `frozen.json` hash at app startup, `python scripts/train.py --check` verifies test-metric reproduction within `1e-4`, and GitHub Actions runs `ruff` and automated tests (including `test_readme_numbers.py` and `test_frozen_integrity.py`) in CI on every push.
