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

from .config import OOF_PREDICTIONS_PATH, TIER_CUTOFFS_PATH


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
