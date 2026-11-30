# Dataset Attribution

- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (`7,043` raw rows, `21` columns)
- **Origin:** Public IBM Telco Customer Churn sample dataset (originally published as an IBM Cognos Analytics sample and redistributed on Kaggle).
- **Terms:** Check the source's terms before commercial redistribution or deployment.
- **Canonical cleaning:** Implemented in `src/retainiq/data.py` (`load_and_clean()`), which coerces `TotalCharges` to numeric, drops the `11` rows with blank `TotalCharges` (`tenure == 0`) and any duplicates, drops `customerID`, and maps `Churn` (`Yes`/`No` -> `1`/`0`), yielding `7,032` rows × `19` input features.
