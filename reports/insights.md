# RetainIQ Business Summary: Who Is Leaving & Where Retention Pays Off

*Prepared for retention and customer-operations leadership. All financial figures below use illustrative unit economics (`$600` value per saved customer, `$50` per retention offer, `30%` offer acceptance/save rate) because the public dataset does not include actual campaign costs or A/B trial results.*

---

## 1. The Core Problem in One Minute
Across **all `7,032` telecom customers** with billing history, **`26.6%` (`1,869` churners)** cancelled service, representing **`$139,130.85/month`** in churned monthly charges. On the **`1,407`-customer held-out test cohort** under the illustrative cost assumptions above, reaching out to every customer with a `$50` retention offer would **simulate a `-$3,030` loss** (compared with **`$0`** for doing nothing) because nearly three-quarters of customers would stay anyway. Using the frozen model paired with a profit-selected `0.25` threshold to target the highest-risk **`44.9%` (`44.85%`)** of that `1,407`-customer test cohort identifies **`82.4%` (`308 of 374`) of held-out churners** (vs. `53.2%` at a `0.50` threshold) and simulates **`$23,890` in illustrative net retention value**—**`49.1%`** of the theoretical test-cohort oracle (`$48,620`) vs. **`$0`** for no outreach and **`-$3,030`** for blanket outreach.

---

## 2. What Drives Customer Churn in the Data
Across all `7,032` cleaned customers, three characteristics separate high-churn accounts from stable ones:
1. **Contract commitment:** Customers on **month-to-month** plans churn at **`42.7%`**, nearly four times the rate of **one-year** contracts (**`11.3%`**) and fifteen times **two-year** contracts (**`2.8%`**).
2. **Customer tenure:** Newer customers (`0–12` months) churn at **`47.7%`** compared with **`9.5%`** for long-standing accounts (`49+` months). Across **all** fiber-optic customers with tenure under `9` months regardless of contract (`n=729`, `99.73%` month-to-month: `727` month-to-month + `2` one-year), **`532` churned (`72.98%`)** (when restricted to month-to-month only: `531 / 727 = 73.04%`). Because the model flags **`100%` (`729 / 729`)** of those `<9`-month fiber accounts at `predicted probability >= 0.25`, the tree's `Early Fiber (<9 mo)` leaf (`tenure <= 8 & Fiber optic`, no contract filter) matches that full cohort (`67.7%` churn on `n=164` test vs. `74.5%` on `n=565` training OOF; **`72.98%`** combined).
3. **Internet service, revenue exposure & payment friction:** **Fiber optic** subscribers churn at **`41.9%`** versus **`19.0%`** for DSL and **`7.4%`** for phone-only accounts (`$100,482.00/month`, or **`72.22%`** of the `$139,130.85/month` total churned monthly charges across all `1,869` churners, comes from month-to-month fiber accounts). Customers paying by **electronic check** churn at **`45.3%`**, compared with **`15.3%–16.7%`** for automatic credit-card or bank-transfer billing.

---

## 3. Who to Target First
- **Top 20% highest-risk tier** captures **`48.9%`** of all churning customers on the held-out test cohort (`2.4x` cumulative lift).
- **Recommended outreach pool (model-flagged `prob >= 0.25`, ~`45%` of customers):** Within this flagged pool, a shallow decision tree splits purely on tenure, internet type, and total spend (no contract condition in the rule); two high-churn fiber profiles stand out for immediate testing:
  1. **`Early Fiber (<9 mo)` (rule: `tenure <= 8 months` & `Fiber optic`; mostly month-to-month at `99.7%`, avg `~$80–$81/month`):** `67.7%` held-out churn (`n=164`, `98.8%` MTM; `74.5%` on `n=565` training OOF, `100%` MTM), simulating **`$71.83` net value per contacted customer**. *Suggested test:* proactive 90-day onboarding and service-quality check paired with a security/support add-on or introductory credit.
  2. **`Mid-Early Fiber (9–21 mo)` (rule: `9–21 months` & `Fiber optic`; mostly month-to-month at `97.7%`, avg `~$87/month`):** `53.5%` held-out churn (`n=99`, `94.9%` MTM; `55.2%` on `n=420` training OOF, `98.3%` MTM), simulating **`$46.36` net value per contacted customer**. *Suggested test:* discounted 1-year contract upgrade combined with automatic payment enrollment.
- **Lower-urgency tail within the flagged pool:** **`Tenured High-Spend (>21 mo)`** customers (rule: `tenure > 21 months` & `TotalCharges > $3,274`; mostly month-to-month at **`76.8%`**, with `23.2%` on one-year contracts, avg `~$98–$101/month`) churn at `29.8%` on the held-out sample—very close to the `27.8%` break-even line (`$3.65` net value per contacted customer). Reserve personalized bill reviews rather than costly cash discounts for this group.

---

## 4. When Retention Outreach Pays — and When It Stops Paying
On the **`1,407`-customer held-out test cohort** under the baseline illustrative assumptions (`$600` retained value, `$50` offer cost, `30%` save rate), targeting flagged customers simulates **`$23,890`** vs. **`$0`** for doing nothing and **`-$3,030`** for blanket outreach. Testing `210` cost/success/value combinations shows the targeting rule remains profitable and beats both naive alternatives in **`127 of 210` scenarios**:
- **When it stops paying (`78` scenarios):** If offer costs are too high relative to save rate and customer value—for instance, on a `$600` customer if a `$50` offer converts `15%` or fewer, or a `$100` offer converts `30%` or fewer—targeted outreach loses money and **doing nothing (`$0`) is better**.
- **When blanket outreach beats targeting (`5` scenarios):** Only when offers are very cheap (`$25`) and highly persuasive (`40%–50%` save rate on `$600–$900` customers), where sending the offer to everyone is already profitable.

---

## 5. Practical Caveats Before Rollout
- **Assumed economics & no causal proof:** Profit estimates assume every contacted churner would otherwise leave and every saved customer preserves `$600`. Only a randomized A/B pilot can measure real offer lift and cannibalization.
- **Static snapshot & new-customer gap:** The data has no calendar dates and excludes `11` brand-new (`tenure=0`) customers lacking billing history, so day-one onboarding accounts should use rule-based check-ins rather than model scores.
- **Descriptive segments & senior-customer review:** Customer segments are a planning aid (moderate resampling stability) rather than rigid rules, and higher flagging among senior accounts (`71.6%` vs `39.6%`) reflects higher historical churn in that group—requiring legal and compliance review before operational use.
