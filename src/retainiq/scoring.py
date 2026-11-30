"""Customer scoring and OOF-decile-derived priority tier assignment.

Priority tier cutoffs are derived from training OOF predicted risk deciles
(saved in reports/tier_cutoffs.json) rather than fixed heuristic thresholds:
- Low:    probability < 50th OOF percentile (Deciles 6-10)
- Medium: 50th <= probability < 80th OOF percentile (Deciles 3-5; includes 0.25 cutoff)
- High:   probability >= 80th OOF percentile (Top 20% risk, Deciles 1-2)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import BUSINESS_ASSUMPTIONS, OOF_PREDICTIONS_PATH, TIER_CUTOFFS_PATH
from .schema import validate_input


def compute_tier_cutoffs(
    oof_path: str | Path = OOF_PREDICTIONS_PATH,
    out_path: str | Path | None = TIER_CUTOFFS_PATH,
) -> dict:
    """Derive Low/Medium/High priority tier cutoffs from training OOF risk deciles."""
    oof_df = pd.read_csv(oof_path)
    probs = oof_df["prob_selected"].astype(float)
    medium_min = round(float(probs.quantile(0.50)), 4)
    high_min = round(float(probs.quantile(0.80)), 4)
    cutoffs = {
        "source": "reports/oof_predictions.csv (prob_selected)",
        "method": "training_oof_risk_deciles",
        "medium_min": medium_min,
        "high_min": high_min,
        "definition": {
            "Low": f"p < {medium_min:.4f} (OOF deciles 6-10, bottom 50% risk)",
            "Medium": f"{medium_min:.4f} <= p < {high_min:.4f} (OOF deciles 3-5)",
            "High": f"p >= {high_min:.4f} (OOF deciles 1-2, top 20% risk)",
        },
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(cutoffs, indent=2) + "\n")
    return cutoffs


def load_tier_cutoffs(path: str | Path = TIER_CUTOFFS_PATH) -> dict:
    """Load priority tier cutoffs from reports/tier_cutoffs.json."""
    return json.loads(Path(path).read_text())


def assign_priority_tier(probabilities: np.ndarray, tier_cutoffs: dict | None = None) -> list[str]:
    """Assign Low, Medium, or High priority tier using OOF-decile cutoffs."""
    cutoffs = load_tier_cutoffs() if tier_cutoffs is None else tier_cutoffs
    p = np.asarray(probabilities, dtype=float)
    med = float(cutoffs["medium_min"])
    high = float(cutoffs["high_min"])
    tiers = np.select([p >= high, p >= med], ["High", "Medium"], default="Low")
    return tiers.tolist()


def score_customers(
    model,
    features: pd.DataFrame,
    threshold: float,
    tier_cutoffs: dict | None = None,
) -> pd.DataFrame:
    """Score validated customer features and return probability, decision, and priority tier."""
    probs = model.predict_proba(features)[:, 1].astype(float)
    decisions = probs >= float(threshold)
    tiers = assign_priority_tier(probs, tier_cutoffs=tier_cutoffs)
    return pd.DataFrame(
        {
            "churn_probability": probs,
            "decision": decisions,
            "priority_tier": tiers,
        },
        index=features.index,
    )


def score_batch(
    model,
    raw_df: pd.DataFrame,
    threshold: float,
    drop_blank_total_charges: bool = False,
    tier_cutoffs: dict | None = None,
    assumptions: dict | None = None,
) -> dict:
    """Validate, score, rank, and summarize a batch CSV DataFrame.

    Never passes customerID or Churn to the model. Preserves customerID if present
    and computes expected net value across flagged rows under stated assumptions.
    """
    features_df, warnings = validate_input(
        raw_df, drop_blank_total_charges=drop_blank_total_charges
    )
    scored = score_customers(
        model, features_df, threshold=threshold, tier_cutoffs=tier_cutoffs
    )

    cfg = BUSINESS_ASSUMPTIONS if assumptions is None else assumptions
    retained_value = float(cfg["retained_value"])
    offer_cost = float(cfg["offer_cost"])
    offer_success = float(cfg["offer_success"])

    out = pd.DataFrame(index=features_df.index)
    if "customerID" in raw_df.columns:
        out["customerID"] = raw_df.loc[features_df.index, "customerID"].astype(str)

    out["churn_probability"] = scored["churn_probability"]
    out["decision"] = scored["decision"]
    out["priority_tier"] = scored["priority_tier"]
    out["expected_net_value"] = (
        out["churn_probability"] * offer_success * retained_value - offer_cost
    )
    for col in ("tenure", "Contract", "InternetService", "MonthlyCharges", "TotalCharges"):
        out[col] = features_df[col]

    if "Churn" in raw_df.columns:
        out["actual_churn"] = raw_df.loc[features_df.index, "Churn"].map({"Yes": 1, "No": 0}).astype(int)

    out = out.sort_values("churn_probability", ascending=False).reset_index(drop=True)

    flagged = out.loc[out["decision"]]
    expected_profit_flagged = float(flagged["expected_net_value"].sum()) if len(flagged) else 0.0
    summary = {
        "n_scored": int(len(out)),
        "n_flagged": int(len(flagged)),
        "share_flagged": float(len(flagged) / len(out)),
        "expected_profit_flagged_illustrative": round(expected_profit_flagged, 2),
        "tier_counts": {
            tier: int((out["priority_tier"] == tier).sum())
            for tier in ("High", "Medium", "Low")
        },
    }
    return {"scored_df": out, "warnings": warnings, "summary": summary}


def compute_retrospective_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    """Compute retrospective classification metrics when Churn labels are included in upload."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    y_pred = (p_arr >= float(threshold)).astype(int)
    has_both = y_arr.min() != y_arr.max()
    return {
        "rows": int(len(y_arr)),
        "actual_churn_rate": round(float(y_arr.mean()), 4),
        "pr_auc": round(float(average_precision_score(y_arr, p_arr)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y_arr, p_arr)), 4) if has_both else None,
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_arr, y_pred, labels=[0, 1]).tolist(),
    }
