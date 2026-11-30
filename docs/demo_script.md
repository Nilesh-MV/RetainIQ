# RetainIQ 2-Minute Demo Video Script

All numbers spoken below match `reports/claims_ledger.md`.

---

### 0:00 – 0:25 | Hook & Problem Framing (Title / README Overview)
- **On screen:** Show `README.md` top summary & Mermaid architecture diagram.
- **Talking points:**
  - "RetainIQ predicts telecom customer churn on `7,032` cleaned IBM Telco records to decide **who** should receive a retention offer and **why**."
  - "Instead of optimizing raw accuracy on an imbalanced `26.58%` churn dataset, we locked away a `1,407`-row stratified test set before tuning and froze a shallow XGBoost pipeline (`PR-AUC 0.6580`, `ROC-AUC 0.8417`) paired with a profit-selected `0.25` threshold that raises test recall from `53.21%` (at `0.50`) to **`82.35%`**."

### 0:25 – 1:05 | Single-Customer Dashboard (`app/app.py`)
- **On screen:** Open Streamlit Single-Customer view (`streamlit run app/app.py`). Select preset **"New fibre customer, month-to-month"** (`3` months tenure, Fiber optic, Electronic check, `$89/mo`), then toggle between **Frozen OOF threshold (`25.0%`)** and **Theoretical break-even (`27.8%`)**.
- **Talking points:**
  - "In the sidebar, we pick a new month-to-month fiber customer. The frozen model flags them in the **High risk tier** (top 20% of training OOF risk, `>= 51.7%`)."
  - "The threshold toggle lets a manager compare the empirically frozen `25.0%` plateau cutoff against the theoretical break-even (`27.8%` under illustrative `$600` retained value, `$50` offer cost, and `30%` save rate)."
  - **Click tab: `Why this score`:** "Below, aggregated SHAP values in **log-odds units** show the customer's top 5 drivers—not global averages—explaining how tenure, contract, and internet service push the risk score up or down."
  - **Click tab: `What if tenure changes`:** "The sensitivity chart simulates how risk drops as tenure increases while holding other inputs fixed."

### 1:05 – 1:30 | Model Health & Guardrails (`Model health` tab)
- **On screen:** Click **`Model health`** tab showing CV vs. locked-test metrics, 95% bootstrap CIs, confusion matrix (`[[710, 323], [66, 308]]`), profit curve, calibration curve, and lift chart.
- **Talking points:**
  - "Every number in `Model health` loads directly from `reports/frozen.json` and `reports/metrics.json`—nothing is hardcoded."
  - "Under our illustrative assumptions, targeting at `0.25` simulates **`$23,890`** test profit (`49.14%` of the `$48,620` oracle) vs. **`$0`** for no outreach and a simulated **`-$3,030`** loss by offering everyone—and we explicitly flag that accuracy (`72.35%`) sits below the `73.42%` majority baseline by design to prioritize recall."

### 1:30 – 2:00 | Customer Portfolio Batch Page (`pages/1_Customer_Portfolio.py`)
- **On screen:** Switch to **`Customer Portfolio`** in the left sidebar. Upload/check bundled Telco CSV, demonstrate the blank-`TotalCharges` consent checkbox, score all `7,032` rows, show priority-tier counts, probability histogram, ranked table, and CSV download button.
- **Talking points:**
  - "For retention operations, the Customer Portfolio page validates any uploaded CSV against our shared `schema.py` rules—requiring explicit consent before dropping the `11` blank `TotalCharges` rows and warning on `tenure == 0` extrapolations."
  - "It ranks customers by churn probability, assigns OOF-decile priority tiers, estimates illustrative expected net value for flagged accounts, and exports an actionable outreach CSV—all backed by `train.py --check` and CI tests."
