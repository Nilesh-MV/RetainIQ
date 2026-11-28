# ============================================
# RETAINIQ - CUSTOMER CHURN INTELLIGENCE
# Single-customer dashboard backed by frozen XGBoost pipeline & single-source modules.
# ============================================

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from retainiq.config import (
    BUSINESS_ASSUMPTIONS,
    FIGURES_DIR,
    FINAL_MODEL_PATH,
    FROZEN_PATH,
    METRICS_PATH,
    TIER_CUTOFFS_PATH,
    compute_break_even_threshold,
    get_frozen_threshold,
)
from retainiq.explain import explain_customer
from retainiq.modeling import check_model_metadata
from retainiq.schema import ALLOWED_CATEGORIES, validate_input
from retainiq.scoring import load_tier_cutoffs, score_customers

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="RetainIQ",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- DESIGN TOKENS ----------------
INK, MUTED, LINE = "#12212B", "#5B6B76", "#DCE2E6"
TEAL = "#0F766E"
LOW, MID, HIGH = "#2F855A", "#B7791F", "#C53030"

# ---------------- LOAD MODEL & REPORTS ----------------
MODEL_PATH = str(FINAL_MODEL_PATH)


@st.cache_resource
def load_model(model_path: str, modified_time: float):
    """Load the fitted frozen pipeline once per app process."""
    del modified_time
    return joblib.load(model_path)


@st.cache_resource
def load_tree_explainer(_model):
    """Cache the SHAP TreeExplainer for fast (<2s) single-customer explanations."""
    return shap.TreeExplainer(_model.named_steps["model"])


@st.cache_data
def load_reports():
    frozen = json.loads(Path(FROZEN_PATH).read_text())
    metrics = json.loads(Path(METRICS_PATH).read_text())
    tier_cutoffs = load_tier_cutoffs(TIER_CUTOFFS_PATH)
    return frozen, metrics, tier_cutoffs


if not os.path.isfile(MODEL_PATH):
    st.error(
        "The trained frozen model was not found at `models/final_model.pkl`. "
        "Run `python scripts/train.py` from the repository root to build it."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH, os.path.getmtime(MODEL_PATH))
    explainer = load_tree_explainer(model)
    frozen_cfg, metrics_cfg, tier_cutoffs = load_reports()
except Exception as exc:
    st.error(
        "RetainIQ could not load the frozen model or report artifacts. "
        "Verify `models/final_model.pkl` and `reports/` exist and dependencies match."
    )
    st.exception(exc)
    st.stop()

meta_warnings = check_model_metadata()
if meta_warnings:
    st.warning("Environment / artifact metadata mismatch detected:\n- " + "\n- ".join(meta_warnings))

MODEL_NAME = f"Frozen {frozen_cfg['model_family'].upper()}"
FROZEN_THRESHOLD = get_frozen_threshold()
TEST_PR_AUC = float(metrics_cfg["pr_auc"])
TEST_ROC_AUC = float(metrics_cfg["roc_auc"])
DEFAULT_BUSINESS = BUSINESS_ASSUMPTIONS.copy()

# ---------------- STYLING ----------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=Manrope:wght@400;500;600;700&display=swap');

.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp button,
.stApp [data-testid="stMetricValue"] {{
    font-family: 'Manrope', system-ui, sans-serif;
}}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .riq-display {{
    font-family: 'Bricolage Grotesque', 'Manrope', sans-serif;
    color: {INK};
    letter-spacing: -0.01em;
}}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] {{
    border: 1px solid {LINE}; border-radius: 8px; background: #FFF;
}}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ font-weight: 600; }}

.riq-top {{
    display:flex; align-items:baseline; justify-content:space-between; gap:16px;
    flex-wrap:wrap; margin-bottom:22px;
}}
.riq-brand {{ font-size:28px; font-weight:700; }}
.riq-sub {{ color:{MUTED}; font-size:14px; margin-top:2px; }}
.riq-chip {{
    font-size:13px; color:{MUTED}; border:1px solid {LINE}; background:#FFF;
    padding:6px 12px; border-radius:999px;
}}
.riq-chip b {{ color:{INK}; }}

.riq-card {{ background:#FFF; border:1px solid {LINE}; border-radius:14px; padding:26px 28px 30px; }}
.riq-row {{ display:flex; align-items:flex-end; justify-content:space-between; gap:20px; flex-wrap:wrap; }}
.riq-prob {{
    font-family:'Bricolage Grotesque',sans-serif; font-size:68px; font-weight:700;
    line-height:1; letter-spacing:-0.03em; color:{INK};
}}
.riq-prob-label {{ color:{MUTED}; font-size:14px; margin-top:6px; }}
.riq-pill {{ font-size:14px; font-weight:700; padding:7px 14px; border-radius:999px; color:#FFF; }}
.riq-msg {{ color:{INK}; font-size:15px; line-height:1.55; margin:18px 0 30px; max-width:680px; }}
.ruler {{ position:relative; height:16px; border-radius:8px; display:flex; }}
.ruler .z {{ height:100%; }}
.ruler .z.first {{ border-radius:8px 0 0 8px; }}
.ruler .z.last {{ border-radius:0 8px 8px 0; }}
.ruler .tick {{
    position:absolute; top:-4px; width:2px; height:24px; background:{INK};
    opacity:.55; transform:translateX(-50%);
}}
.ruler .pin {{
    position:absolute; top:-8px; width:6px; height:32px; background:{INK};
    border-radius:3px; transform:translateX(-50%); box-shadow:0 0 0 3px #FFF;
}}
.ruler-zones {{ position:relative; height:20px; margin-top:14px; font-size:12px; font-weight:600; color:{MUTED}; }}
.ruler-zones span {{ position:absolute; transform:translateX(-50%); white-space:nowrap; }}
.ruler-note {{ margin-top:8px; font-size:13px; color:{MUTED}; line-height:1.5; }}

.riq-tile {{ background:#FFF; border:1px solid {LINE}; border-radius:10px; padding:16px 18px; }}
.riq-tile .l {{ color:{MUTED}; font-size:13px; }}
.riq-tile .v {{ font-family:'Bricolage Grotesque',sans-serif; font-size:26px; font-weight:700; margin-top:4px; }}
.riq-tile .n {{ color:{MUTED}; font-size:12px; margin-top:2px; }}
.riq-action {{
    display:flex; gap:14px; align-items:flex-start; background:#FFF;
    border:1px solid {LINE}; border-left:4px solid {TEAL}; border-radius:8px;
    padding:14px 18px; margin-bottom:10px; font-size:15px; line-height:1.5;
}}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; padding:10px 14px; }}
[data-testid="stMetric"] {{ background:#FFF; border:1px solid {LINE}; border-radius:10px; padding:14px 16px; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:8px; }}
@media (max-width:640px) {{ .riq-prob {{ font-size:52px; }} .riq-card {{ padding:20px; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; }} }}

.riq-tiles {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:12px; margin-top:14px; }}
.riq-snap {{ display:flex; flex-wrap:wrap; gap:8px; margin:0 0 18px; }}
.riq-snap span {{
    font-size:13px; color:{INK}; background:#FFF; border:1px solid {LINE};
    border-radius:999px; padding:5px 12px;
}}
[data-testid="stSidebarUserContent"] {{ padding-top:1rem; }}
footer {{ visibility:hidden; }}
.stTabs {{ margin-top:10px; }}
@media (max-width:760px) {{ .riq-tiles {{ grid-template-columns:1fr; }} }}
</style>
""",
    unsafe_allow_html=True,
)


def style_fig(fig, height=320, **layout):
    """Apply consistent RetainIQ styling to Plotly charts."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=24, t=14, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, sans-serif", color=INK, size=13),
        **layout,
    )
    fig.update_xaxes(gridcolor="#E7ECEF", zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#E7ECEF", zeroline=False, linecolor=LINE)
    return fig


def show(fig):
    """Display a Plotly chart without the toolbar."""
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_html(markup: str):
    """Render trusted, app-generated HTML with st.markdown."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------- CUSTOMER PRESETS ----------------
PRESETS = {
    "Blank customer": {},
    "New fibre customer, month-to-month": {
        "tenure": 3,
        "internet": "Fiber optic",
        "contract": "Month-to-month",
        "payment": "Electronic check",
        "monthly": 89.0,
        "total": 267.0,
        "security": "No",
        "backup": "No",
        "device": "No",
        "tech": "No",
        "tv": "No",
        "movies": "No",
        "partner": "No",
        "dependents": "No",
        "paperless": "Yes",
    },
    "Long-term customer on a two-year plan": {
        "tenure": 60,
        "internet": "DSL",
        "contract": "Two year",
        "payment": "Bank transfer (automatic)",
        "monthly": 58.0,
        "total": 3480.0,
        "security": "Yes",
        "backup": "Yes",
        "device": "Yes",
        "tech": "Yes",
        "tv": "No",
        "movies": "No",
        "partner": "Yes",
        "dependents": "Yes",
        "paperless": "No",
    },
}

THRESHOLD_MODES = [
    f"Frozen OOF threshold ({FROZEN_THRESHOLD:.1%})",
    "Theoretical break-even from inputs",
]

WIDGET_DEFAULTS = {
    "tenure": 12,
    "contract": "Month-to-month",
    "monthly": 70.0,
    "total": 840.0,
    "payment": "Electronic check",
    "paperless": "Yes",
    "internet": "DSL",
    "security": "No",
    "backup": "No",
    "device": "No",
    "tech": "No",
    "tv": "No",
    "movies": "No",
    "phone": "Yes",
    "lines": "No",
    "gender": "Male",
    "senior": 0,
    "partner": "No",
    "dependents": "No",
    "threshold_mode": THRESHOLD_MODES[0],
    **DEFAULT_BUSINESS,
}


def apply_preset():
    """Copy the selected example profile into the sidebar widget state."""
    selected = st.session_state.get("customer_preset", "Blank customer")
    values = {**WIDGET_DEFAULTS, **PRESETS.get(selected, {})}

    if values["internet"] == "No":
        for key in ("security", "backup", "device", "tech", "tv", "movies"):
            values[key] = "No internet service"
    else:
        for key in ("security", "backup", "device", "tech", "tv", "movies"):
            if values[key] == "No internet service":
                values[key] = "No"

    if values["phone"] == "No":
        values["lines"] = "No phone service"
    elif values["lines"] == "No phone service":
        values["lines"] = "No"

    for key, value in values.items():
        if key not in DEFAULT_BUSINESS and key != "threshold_mode":
            st.session_state[key] = value


for key, value in WIDGET_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value
if "customer_preset" not in st.session_state:
    st.session_state["customer_preset"] = "Blank customer"

sb = st.sidebar
sb.markdown("### Customer profile")
sb.selectbox(
    "Start from an example",
    list(PRESETS.keys()),
    key="customer_preset",
    on_change=apply_preset,
)

with sb.expander("Account and billing", expanded=True):
    tenure = st.slider("Tenure (months)", min_value=1, max_value=72, key="tenure")
    contract = st.selectbox("Contract", list(ALLOWED_CATEGORIES["Contract"]), key="contract")
    monthly_charges = st.number_input(
        "Monthly charges ($)", min_value=0.0, max_value=200.0, step=0.5, key="monthly"
    )
    total_charges = st.number_input(
        "Total charges to date ($)",
        min_value=0.0,
        max_value=10000.0,
        step=10.0,
        key="total",
        help="Use the customer's recorded total charges when known. Example profiles prefill tenure × monthly.",
    )
    payment_method = st.selectbox(
        "Payment method",
        list(ALLOWED_CATEGORIES["PaymentMethod"]),
        key="payment",
    )
    paperless_billing = st.selectbox(
        "Paperless billing", list(ALLOWED_CATEGORIES["PaperlessBilling"]), key="paperless"
    )

with sb.expander("Services", expanded=True):
    internet_service = st.selectbox(
        "Internet service", list(ALLOWED_CATEGORIES["InternetService"]), key="internet"
    )

    def service_addon(label, key):
        if internet_service == "No":
            st.session_state[key] = "No internet service"
            return st.selectbox(label, ["No internet service"], key=key, disabled=True)
        options = ["Yes", "No"]
        if st.session_state.get(key) not in options:
            st.session_state[key] = "No"
        return st.selectbox(label, options, key=key)

    online_security = service_addon("Online security", "security")
    online_backup = service_addon("Online backup", "backup")
    device_protection = service_addon("Device protection", "device")
    tech_support = service_addon("Tech support", "tech")
    streaming_tv = service_addon("Streaming TV", "tv")
    streaming_movies = service_addon("Streaming movies", "movies")

    phone_service = st.selectbox(
        "Phone service", list(ALLOWED_CATEGORIES["PhoneService"]), key="phone"
    )
    if phone_service == "No":
        st.session_state["lines"] = "No phone service"
        multiple_lines = st.selectbox(
            "Multiple lines", ["No phone service"], key="lines", disabled=True
        )
    else:
        if st.session_state.get("lines") == "No phone service":
            st.session_state["lines"] = "No"
        multiple_lines = st.selectbox("Multiple lines", ["Yes", "No"], key="lines")

with sb.expander("Household", expanded=False):
    gender = st.selectbox("Gender", list(ALLOWED_CATEGORIES["gender"]), key="gender")
    senior_citizen = st.selectbox("Senior citizen", [0, 1], key="senior")
    partner = st.selectbox("Partner", list(ALLOWED_CATEGORIES["Partner"]), key="partner")
    dependents = st.selectbox("Dependents", list(ALLOWED_CATEGORIES["Dependents"]), key="dependents")

with sb.expander("Decision threshold & assumptions", expanded=False):
    st.caption(
        "Illustrative assumptions only. The Telco dataset contains no retention-offer costs, "
        "customer value, or offer success data."
    )
    threshold_mode = st.radio(
        "Operating threshold rule",
        THRESHOLD_MODES,
        key="threshold_mode",
        help=(
            f"The frozen threshold ({FROZEN_THRESHOLD:.1%}) was selected on the flat training-OOF "
            "expected-profit plateau (22%–27%). The theoretical break-even threshold "
            "= cost / (success * retained_value) assumes perfectly calibrated probabilities and "
            "linear unit economics; uncalibrated scores and empirical variance explain why they can differ."
        ),
    )
    retained_value = st.number_input(
        "Value of a retained customer ($)",
        min_value=50,
        max_value=5000,
        step=50,
        key="retained_value",
    )
    offer_cost = st.number_input(
        "Cost of one retention offer ($)",
        min_value=1,
        max_value=1000,
        step=5,
        key="offer_cost",
    )
    offer_success = st.slider(
        "Offer success rate",
        min_value=0.05,
        max_value=1.0,
        step=0.05,
        key="offer_success",
    )

# ---------------- BUILD & VALIDATE MODEL INPUT ----------------
customer_data = pd.DataFrame(
    {
        "gender": [gender],
        "SeniorCitizen": [int(senior_citizen)],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [int(tenure)],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [float(monthly_charges)],
        "TotalCharges": [float(total_charges)],
    }
)

try:
    validated_data, input_warnings = validate_input(customer_data)
    break_even_threshold = compute_break_even_threshold(offer_cost, offer_success, retained_value)
    use_break_even = threshold_mode == THRESHOLD_MODES[1]
    active_threshold = break_even_threshold if use_break_even else FROZEN_THRESHOLD
    scored = score_customers(
        model, validated_data, threshold=active_threshold, tier_cutoffs=tier_cutoffs
    )
except Exception as exc:
    st.error("Could not validate or score the entered customer profile.")
    st.exception(exc)
    st.stop()

for w in input_warnings:
    st.warning(w)

churn_probability = float(scored["churn_probability"].iloc[0])
priority_tier = str(scored["priority_tier"].iloc[0])
decision_flag = bool(scored["decision"].iloc[0])

# ---------------- TIER & DECISION DISPLAY ----------------
low_cut = float(tier_cutoffs["medium_min"])
high_cut = float(tier_cutoffs["high_min"])
expected_gain = churn_probability * offer_success * retained_value - offer_cost
break_even_unreachable = active_threshold >= 1.0

if break_even_unreachable:
    risk_label, risk_color = "No offer priority", MUTED
    risk_message = (
        "The active break-even threshold is at or above 100%, so no churn probability "
        "can produce positive expected value under these assumptions."
    )
elif priority_tier == "Low":
    risk_label, risk_color = "Low risk tier", LOW
    risk_message = (
        f"Risk falls in OOF deciles 6–10 (< {low_cut:.1%}). "
        + ("Below the active decision threshold; continue regular engagement."
           if not decision_flag
           else "Meets the active threshold despite Low tier.")
    )
elif priority_tier == "Medium":
    risk_label, risk_color = "Medium risk tier", MID
    risk_message = (
        f"Risk falls in OOF deciles 3–5 ({low_cut:.1%}–{high_cut:.1%}). "
        + ("Meets or exceeds the active threshold; a retention offer is flagged."
           if decision_flag
           else "Below the active threshold; consider low-cost monitoring.")
    )
else:
    risk_label, risk_color = "High risk tier", HIGH
    risk_message = (
        f"Risk falls in the top 20% of training OOF risk (>= {high_cut:.1%}, deciles 1–2). "
        + ("Meets or exceeds the active threshold; high-priority outreach flagged."
           if decision_flag
           else "Below the active threshold under current cost assumptions.")
    )

# ---------------- HEADER ----------------
render_html(
    f"""
<div class="riq-top">
  <div>
    <div class="riq-brand riq-display">RetainIQ</div>
    <div class="riq-sub">Score a telecom customer, inspect local SHAP drivers, and compare targeting thresholds.</div>
  </div>
  <div class="riq-chip">
    <b>{MODEL_NAME}</b> &nbsp;|&nbsp; Test PR-AUC {TEST_PR_AUC:.3f} &nbsp;|&nbsp; ROC-AUC {TEST_ROC_AUC:.3f}
  </div>
</div>
"""
)

snapshot = [
    f"{int(tenure)} months tenure",
    contract,
    "No internet service" if internet_service == "No" else f"{internet_service} internet",
    f"&#36;{monthly_charges:,.2f} per month",
    payment_method,
]
render_html('<div class="riq-snap">' + "".join(f"<span>{item}</span>" for item in snapshot) + "</div>")

# ---------------- RESULT CARD ----------------
p_pct, low_pct, high_pct = churn_probability * 100, low_cut * 100, high_cut * 100
tick_pct = min(max(active_threshold * 100, 0.0), 100.0)

zone_labels = "".join(
    f'<span style="left:{(start + end) / 2}%">{name}</span>'
    for name, start, end in (
        ("Low", 0, low_pct),
        ("Medium", low_pct, high_pct),
        ("High", high_pct, 100),
    )
    if end - start >= 8
)
tick = "" if break_even_unreachable else f'<div class="tick" style="left:{tick_pct}%"></div>'
ruler_note = (
    "Break-even threshold is >= 100%; no offer yields positive expected value."
    if break_even_unreachable
    else (
        f"Risk bands from OOF deciles (Low < {low_cut:.1%}, Medium {low_cut:.1%}–{high_cut:.1%}, "
        f"High >= {high_cut:.1%}). Dark tick marks active cutoff at {active_threshold:.1%} "
        f"(frozen OOF cutoff: {FROZEN_THRESHOLD:.1%}; theoretical break-even: {break_even_threshold:.1%})."
    )
)

render_html(
    f"""
<div class="riq-card">
  <div class="riq-row">
    <div>
      <div class="riq-prob">{p_pct:.1f}%</div>
      <div class="riq-prob-label">Predicted churn probability ({MODEL_NAME})</div>
    </div>
    <span class="riq-pill" style="background:{risk_color}">{risk_label}</span>
  </div>
  <div class="riq-msg">{risk_message}</div>
  <div class="ruler">
    <div class="z first" style="width:{low_pct}%; background:{LOW}55"></div>
    <div class="z" style="width:{high_pct - low_pct}%; background:{MID}66"></div>
    <div class="z last" style="width:{100 - high_pct}%; background:{HIGH}66"></div>
    {tick}
    <div class="pin" style="left:{p_pct}%"></div>
  </div>
  <div class="ruler-zones">{zone_labels}</div>
  <div class="ruler-note">{ruler_note}</div>
</div>
"""
)

decision = (
    "No profitable offer"
    if break_even_unreachable
    else ("Consider an offer" if decision_flag else "Hold off")
)
gain_color = TEAL if expected_gain >= 0 else HIGH
render_html(
    f"""
<div class="riq-tiles">
  <div class="riq-tile"><div class="l">Illustrative decision</div>
    <div class="v" style="color:{risk_color}">{decision}</div>
    <div class="n">Active cutoff: {"Above 100%" if break_even_unreachable else f"{active_threshold:.1%}"}</div></div>
  <div class="riq-tile"><div class="l">Expected net value per targeted customer</div>
    <div class="v" style="color:{gain_color}">{"+" if expected_gain >= 0 else "-"}&#36;{abs(expected_gain):,.2f}</div>
    <div class="n">prob × success × retained value − offer cost</div></div>
  <div class="riq-tile"><div class="l">Break-even vs. frozen threshold</div>
    <div class="v">
      {"Above 100%" if break_even_threshold >= 1.0 else f"{break_even_threshold:.1%}"} vs {FROZEN_THRESHOLD:.1%}
    </div>
    <div class="n">Theoretical break-even vs. frozen OOF plateau cutoff</div></div>
</div>
"""
)

st.caption(
    "Illustrative assumptions only: business-value figures are not measured RetainIQ outcomes and assume "
    "every contacted churner would otherwise leave and every successful retention preserves the stated value."
)

# ---------------- TABS ----------------
tab_why, tab_act, tab_whatif, tab_model = st.tabs(
    ["Why this score", "Recommended actions", "What if tenure changes", "Model health"]
)

# ---------------- WHY: LOCAL SHAP EXPLANATION ----------------
with tab_why:
    st.markdown("#### Local explanation: top 5 drivers for this customer")
    st.caption(
        "SHAP TreeExplainer contributions aggregated back to the 19 original input features "
        "in **log-odds** units (positive = increases predicted churn risk; negative = decreases risk). "
        "SHAP describes model associations, not causality."
    )
    local_exp = explain_customer(model, validated_data, top_k=5, explainer=explainer)
    drivers_df = pd.DataFrame(local_exp["top_drivers"])
    top1 = drivers_df.iloc[0]
    top2 = drivers_df.iloc[1]
    st.info(
        f"**Summary:** Predicted probability **{local_exp['probability']:.1%}** "
        f"(base log-odds `{local_exp['base_value']:+.3f}` → customer margin `{local_exp['margin']:+.3f}`). "
        f"The strongest driver is `{top1['feature']}={top1['value']}` "
        f"({top1['contribution']:+.3f} log-odds, {top1['direction']}), "
        f"followed by `{top2['feature']}={top2['value']}` ({top2['contribution']:+.3f} log-odds, {top2['direction']})."
    )

    plot_df = drivers_df.iloc[::-1].copy()
    plot_df["label"] = [f"{r['feature']} = {r['value']}" for _, r in plot_df.iterrows()]
    bar_colors = [HIGH if c > 0 else LOW for c in plot_df["contribution"]]
    local_fig = go.Figure(
        go.Bar(
            x=plot_df["contribution"],
            y=plot_df["label"],
            orientation="h",
            marker=dict(color=bar_colors),
            text=[f"{c:+.3f}" for c in plot_df["contribution"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    style_fig(
        local_fig,
        320,
        xaxis_title="SHAP contribution (log-odds units)",
        showlegend=False,
    )
    local_fig.add_vline(x=0, line_color=INK, line_width=1)
    show(local_fig)

# ---------------- RECOMMENDED ACTIONS ----------------
with tab_act:
    recommendations = []
    if contract == "Month-to-month":
        recommendations.append("Consider an incentive for moving to a longer-term contract.")
    if payment_method == "Electronic check":
        recommendations.append("Promote automatic payment options if they suit the customer's preferences.")
    if internet_service == "Fiber optic":
        recommendations.append("Review fiber pricing and service satisfaction with the customer.")
    if internet_service != "No" and tech_support == "No":
        recommendations.append("Consider a support-focused plan or make technical support options clearer.")
    if internet_service != "No" and online_security == "No":
        recommendations.append("Consider whether an online-security add-on or bundle would meet the customer's needs.")
    if tenure < 12:
        recommendations.append("The customer is relatively new; consider onboarding support and early engagement.")
    if monthly_charges > 80:
        recommendations.append("Review the bill and plan fit to identify avoidable cost or service dissatisfaction.")
    if not recommendations:
        recommendations.append("Continue regular engagement and monitor the customer's predicted churn risk.")

    st.caption(
        "These are rule-based hypotheses derived from profile fields—not causal interventions validated by experiment."
    )
    for recommendation in recommendations:
        st.markdown(
            f'<div class="riq-action"><span>→</span><span>{recommendation}</span></div>',
            unsafe_allow_html=True,
        )

# ---------------- WHAT-IF TENURE ANALYSIS ----------------
with tab_whatif:
    st.markdown("#### Estimated sensitivity to tenure")
    st.caption(
        "Illustrative scenario: tenure changes and TotalCharges is estimated as tenure × current monthly charges. "
        "Real billing histories may differ, so treat this as a sensitivity analysis—not a factual forecast."
    )

    rows = []
    for hypothetical_tenure in range(1, 73, 3):
        hypothetical_row = validated_data.copy()
        hypothetical_row["tenure"] = hypothetical_tenure
        hypothetical_row["TotalCharges"] = hypothetical_tenure * monthly_charges
        probability = float(model.predict_proba(hypothetical_row)[0][1]) * 100
        rows.append(
            {
                "Tenure (months)": hypothetical_tenure,
                "Churn probability (%)": probability,
            }
        )

    sensitivity_df = pd.DataFrame(rows)
    sensitivity_fig = go.Figure()
    sensitivity_fig.add_trace(
        go.Scatter(
            x=sensitivity_df["Tenure (months)"],
            y=sensitivity_df["Churn probability (%)"],
            mode="lines",
            line=dict(color=TEAL, width=3),
            fill="tozeroy",
            fillcolor="rgba(15,118,110,0.10)",
            hovertemplate="%{x} months: %{y:.1f}%<extra></extra>",
            name="Scenario",
        )
    )
    if not break_even_unreachable:
        sensitivity_fig.add_hline(
            y=active_threshold * 100,
            line_dash="dash",
            line_color=HIGH,
            annotation_text=f"Active threshold ({active_threshold:.1%})",
            annotation_position="top right",
        )
    sensitivity_fig.add_trace(
        go.Scatter(
            x=[tenure],
            y=[churn_probability * 100],
            mode="markers",
            marker=dict(size=13, color=risk_color, line=dict(width=3, color="#FFFFFF")),
            hovertemplate="Current profile: %{y:.1f}%<extra></extra>",
            name="Current profile",
        )
    )
    style_fig(
        sensitivity_fig,
        360,
        xaxis_title="Tenure (months)",
        yaxis_title="Churn probability (%)",
        showlegend=False,
    )
    sensitivity_fig.update_yaxes(rangemode="tozero")
    show(sensitivity_fig)

# ---------------- MODEL HEALTH ----------------
with tab_model:
    st.markdown(f"#### {MODEL_NAME} performance (CV vs. locked test)")
    st.caption(
        f"All metrics below are loaded dynamically from `reports/frozen.json` and `reports/metrics.json` "
        f"(frozen {metrics_cfg['frozen_date']}, test n={metrics_cfg['test_rows']:,}, "
        f"majority-class baseline accuracy {metrics_cfg['majority_class_accuracy']:.2%})."
    )

    cv_xgb = frozen_cfg["cv_summary"]["tuned_xgboost"]
    test_at_t = metrics_cfg["at_frozen_threshold"]
    cis = metrics_cfg["bootstrap_95ci_1000"]

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Test PR-AUC (95% CI)",
        f"{metrics_cfg['pr_auc']:.4f}",
        f"CV: {cv_xgb['pr_auc_mean']:.4f} ± {cv_xgb['pr_auc_std']:.4f}",
    )
    c2.metric(
        "Test ROC-AUC (95% CI)",
        f"{metrics_cfg['roc_auc']:.4f}",
        f"CV: {cv_xgb['roc_auc_mean']:.4f} ± {cv_xgb['roc_auc_std']:.4f}",
    )
    c3.metric(
        "Test Brier Score",
        f"{metrics_cfg['brier_score']:.5f}",
        f"CV: {cv_xgb['brier_mean']:.4f}",
    )

    c4, c5, c6 = st.columns(3)
    c4.metric(
        f"Test Recall @ {FROZEN_THRESHOLD:.2f}",
        f"{test_at_t['recall']:.2%}",
        f"95% CI [{cis['recall_95ci'][0]:.1%}, {cis['recall_95ci'][1]:.1%}]",
    )
    c5.metric(f"Test Precision @ {FROZEN_THRESHOLD:.2f}", f"{test_at_t['precision']:.2%}")
    c6.metric(
        f"Test Accuracy @ {FROZEN_THRESHOLD:.2f}",
        f"{test_at_t['accuracy']:.2%}",
        f"Majority class: {metrics_cfg['majority_class_accuracy']:.2%}",
    )

    st.markdown(f"#### Held-out test confusion matrix (threshold = {FROZEN_THRESHOLD:.2f})")
    cm = test_at_t["confusion_matrix"]
    confusion_df = pd.DataFrame(
        cm,
        index=["Actual: No Churn", "Actual: Churn"],
        columns=["Predicted: No Churn", "Predicted: Churn"],
    )
    st.dataframe(confusion_df, width="stretch")

    st.info(
        f"**CI summary (1,000 bootstrap resamples):** "
        f"PR-AUC `[{cis['pr_auc_95ci'][0]:.4f}, {cis['pr_auc_95ci'][1]:.4f}]`, "
        f"ROC-AUC `[{cis['roc_auc_95ci'][0]:.4f}, {cis['roc_auc_95ci'][1]:.4f}]`, "
        f"Recall `[{cis['recall_95ci'][0]:.4f}, {cis['recall_95ci'][1]:.4f}]`. "
        f"Illustrative test expected profit at `{FROZEN_THRESHOLD:.2f}`: "
        f"**${test_at_t['expected_profit_illustrative']:,.0f}** "
        f"(${test_at_t['expected_profit_per_customer_illustrative']:.2f}/customer; "
        "assumes $600 retained value, $50 offer cost, 30% offer success)."
    )

    st.markdown("#### Evaluation & business impact charts")
    fig_cols = st.columns(3)
    for col_box, fname, caption in [
        (fig_cols[0], "profit_vs_share_contacted.png", "Profit curve (illustrative assumptions)"),
        (fig_cols[1], "calibration_test_reliability.png", "Held-out test calibration curve"),
        (fig_cols[2], "lift_and_gain.png", "Decile lift & cumulative gain"),
    ]:
        fpath = Path(FIGURES_DIR) / fname
        if fpath.is_file():
            col_box.image(str(fpath), caption=caption, width="stretch")
