"""Batch customer portfolio scoring page using single-source RetainIQ modules."""

import os

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from retainiq.config import (
    BUSINESS_ASSUMPTIONS,
    DATA_PATH,
    FINAL_MODEL_PATH,
    TIER_CUTOFFS_PATH,
    compute_break_even_threshold,
    get_frozen_threshold,
)
from retainiq.modeling import check_model_metadata
from retainiq.scoring import compute_retrospective_metrics, load_tier_cutoffs, score_batch

st.set_page_config(
    page_title="Customer Portfolio | RetainIQ",
    page_icon="📊",
    layout="wide",
)

INK, MUTED, LINE = "#12212B", "#5B6B76", "#DCE2E6"
TEAL, LOW, MID, HIGH = "#0F766E", "#2F855A", "#B7791F", "#C53030"


@st.cache_resource
def load_model(model_path: str, modified_time: float):
    del modified_time
    return joblib.load(model_path)


if not os.path.isfile(FINAL_MODEL_PATH):
    st.error(
        "The frozen model was not found at `models/final_model.pkl`. "
        "Run `python scripts/train.py` from the repository root first."
    )
    st.stop()

model = load_model(str(FINAL_MODEL_PATH), os.path.getmtime(FINAL_MODEL_PATH))
tier_cutoffs = load_tier_cutoffs(TIER_CUTOFFS_PATH)
FROZEN_THRESHOLD = get_frozen_threshold()

meta_warnings = check_model_metadata()
if meta_warnings:
    st.warning("Environment / artifact metadata mismatch detected:\n- " + "\n- ".join(meta_warnings))

st.title("Customer Portfolio Batch Scoring")
st.caption(
    "Upload a Telco CSV (with or without `customerID` and `Churn`; `Churn` is never passed to the model) "
    "to rank customers by predicted churn risk, inspect priority tiers, and export scored results."
)

# ---------------- SIDEBAR CONTROLS ----------------
sb = st.sidebar
sb.markdown("### Batch threshold & assumptions")
THRESHOLD_MODES = [
    f"Frozen OOF threshold ({FROZEN_THRESHOLD:.1%})",
    "Theoretical break-even from inputs",
]
threshold_mode = sb.radio(
    "Operating threshold rule",
    THRESHOLD_MODES,
    key="portfolio_threshold_mode",
    help=(
        f"The frozen threshold ({FROZEN_THRESHOLD:.1%}) was selected on the flat training-OOF "
        "expected-profit plateau (22%–27%). The theoretical break-even threshold "
        "= cost / (success * retained_value) assumes perfectly calibrated probabilities and "
        "linear unit economics; uncalibrated scores and empirical variance explain why they can differ."
    ),
)
retained_value = sb.number_input(
    "Value of a retained customer ($)",
    min_value=50,
    max_value=5000,
    value=int(BUSINESS_ASSUMPTIONS["retained_value"]),
    step=50,
    key="portfolio_retained_value",
)
offer_cost = sb.number_input(
    "Cost of one retention offer ($)",
    min_value=1,
    max_value=1000,
    value=int(BUSINESS_ASSUMPTIONS["offer_cost"]),
    step=5,
    key="portfolio_offer_cost",
)
offer_success = sb.slider(
    "Offer success rate",
    min_value=0.05,
    max_value=1.0,
    value=float(BUSINESS_ASSUMPTIONS["offer_success"]),
    step=0.05,
    key="portfolio_offer_success",
)

break_even_threshold = compute_break_even_threshold(offer_cost, offer_success, retained_value)
active_threshold = (
    break_even_threshold if threshold_mode == THRESHOLD_MODES[1] else FROZEN_THRESHOLD
)
assumptions = {
    "retained_value": retained_value,
    "offer_cost": offer_cost,
    "offer_success": offer_success,
}

# ---------------- FILE UPLOAD / SAMPLE ----------------
col_up, col_opt = st.columns([2, 1])
with col_up:
    uploaded = st.file_uploader(
        "Upload customer CSV (19 required feature columns; `customerID` and `Churn` optional)",
        type=["csv"],
        key="portfolio_csv",
    )
with col_opt:
    use_sample = st.checkbox(
        "Use bundled public Telco CSV",
        value=False,
        key="portfolio_use_sample",
    )
    drop_blank_tc = st.checkbox(
        "Exclude rows with blank TotalCharges (requires consent)",
        value=False,
        key="portfolio_drop_blank_tc",
        help="The public Telco CSV contains 11 tenure-0 rows with blank TotalCharges.",
    )

raw_df = None
if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        st.stop()
elif use_sample:
    raw_df = pd.read_csv(DATA_PATH)
else:
    st.info("Upload a CSV file or select **Use bundled public Telco CSV** to score a portfolio.")
    st.stop()

try:
    result = score_batch(
        model,
        raw_df,
        threshold=active_threshold,
        drop_blank_total_charges=drop_blank_tc,
        tier_cutoffs=tier_cutoffs,
        assumptions=assumptions,
    )
except ValueError as err:
    st.error(f"Input validation error: {err}")
    if "TotalCharges" in str(err) and not drop_blank_tc:
        st.info(
            "Check **Exclude rows with blank TotalCharges (requires consent)** above "
            "if you want to drop those rows and score the rest of the file."
        )
    st.stop()

for w in result["warnings"]:
    st.warning(w)

scored_df = result["scored_df"]
summary = result["summary"]

# ---------------- KPI SUMMARY ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers scored", f"{summary['n_scored']:,}")
k2.metric(
    f"Flagged (>= {active_threshold:.1%})",
    f"{summary['n_flagged']:,}",
    f"{summary['share_flagged']:.1%} of portfolio",
)
k3.metric(
    "Expected net value (flagged, illustrative)",
    f"${summary['expected_profit_flagged_illustrative']:,.0f}",
)
k4.metric(
    "Break-even vs. frozen",
    f"{break_even_threshold:.1%} vs {FROZEN_THRESHOLD:.1%}",
)
st.caption(
    "Illustrative expected net value assumes each retained churner saves the stated value, "
    "each offer costs the stated amount, and probabilities reflect churn risk."
)

# ---------------- CHARTS ----------------
c_tier, c_hist = st.columns(2)
with c_tier:
    tier_order = ["High", "Medium", "Low"]
    tier_counts = pd.DataFrame(
        {
            "Priority tier": tier_order,
            "Customers": [summary["tier_counts"][t] for t in tier_order],
        }
    )
    tier_fig = px.bar(
        tier_counts,
        x="Priority tier",
        y="Customers",
        color="Priority tier",
        color_discrete_map={"High": HIGH, "Medium": MID, "Low": LOW},
        text="Customers",
        title=(
            f"Customer counts by OOF-decile priority tier "
            f"(Med >= {tier_cutoffs['medium_min']:.1%}, High >= {tier_cutoffs['high_min']:.1%})"
        ),
    )
    tier_fig.update_layout(showlegend=False, height=340)
    st.plotly_chart(tier_fig, width="stretch", config={"displayModeBar": False})

with c_hist:
    hist_fig = go.Figure(
        go.Histogram(
            x=scored_df["churn_probability"] * 100,
            nbinsx=25,
            marker_color=TEAL,
            name="Customers",
        )
    )
    if active_threshold < 1.0:
        hist_fig.add_vline(
            x=active_threshold * 100,
            line_dash="dash",
            line_color=HIGH,
            annotation_text=f"Active cutoff ({active_threshold:.1%})",
        )
    hist_fig.update_layout(
        title="Distribution of predicted churn probabilities",
        xaxis_title="Predicted churn probability (%)",
        yaxis_title="Number of customers",
        height=340,
    )
    st.plotly_chart(hist_fig, width="stretch", config={"displayModeBar": False})

# ---------------- RANKED TABLE & EXPORT ----------------
st.markdown("#### Ranked customer risk table")
display_df = scored_df.copy()
st.dataframe(display_df, width="stretch")

csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download scored portfolio CSV",
    data=csv_bytes,
    file_name="retainiq_scored_portfolio.csv",
    mime="text/csv",
)

# ---------------- RETROSPECTIVE METRICS IF CHURN UPLOADED ----------------
if "actual_churn" in scored_df.columns:
    st.markdown("#### Retrospective metrics (uploaded `Churn` column)")
    st.warning(
        "The uploaded CSV contains `Churn` labels. Note that the public Telco CSV includes the "
        "training split used to fit this model, so these retrospective numbers are **not** out-of-sample "
        "test performance and must not be quoted as such."
    )
    retro = compute_retrospective_metrics(
        scored_df["actual_churn"].to_numpy(),
        scored_df["churn_probability"].to_numpy(),
        threshold=active_threshold,
    )
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("PR-AUC (retrospective)", f"{retro['pr_auc']:.4f}" if retro["pr_auc"] is not None else "N/A")
    r2.metric("ROC-AUC (retrospective)", f"{retro['roc_auc']:.4f}" if retro["roc_auc"] is not None else "N/A")
    r3.metric("Recall", f"{retro['recall']:.2%}")
    r4.metric("Precision", f"{retro['precision']:.2%}")
    r5.metric("F1-score", f"{retro['f1']:.2%}")

    cm_df = pd.DataFrame(
        retro["confusion_matrix"],
        index=["Actual: No Churn", "Actual: Churn"],
        columns=["Predicted: No Churn", "Predicted: Churn"],
    )
    st.dataframe(cm_df, width="stretch")
