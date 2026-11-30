"""Verify that headline numbers in README.md and docs/resume_bullets.md match report artifacts."""
from decimal import Decimal, ROUND_HALF_UP
import json
import re

import pandas as pd

from retainiq.config import PROJECT_ROOT


def _readme_text() -> str:
    return (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")


def _resume_text() -> str:
    return (PROJECT_ROOT / "docs" / "resume_bullets.md").read_text(encoding="utf-8")


def _insights_text() -> str:
    return (PROJECT_ROOT / "reports" / "insights.md").read_text(encoding="utf-8")


def test_readme_metrics_match_reports():
    readme = _readme_text()
    metrics = json.loads((PROJECT_ROOT / "reports" / "metrics.json").read_text())
    cis = metrics["bootstrap_95ci_1000"]
    at_t = metrics["at_frozen_threshold"]

    # PR-AUC & 95% CI
    assert f"{metrics['pr_auc']:.4f}" in readme
    assert f"[{cis['pr_auc_95ci'][0]:.4f}, {cis['pr_auc_95ci'][1]:.4f}]" in readme

    # ROC-AUC & 95% CI
    assert f"{metrics['roc_auc']:.4f}" in readme
    assert f"[{cis['roc_auc_95ci'][0]:.4f}, {cis['roc_auc_95ci'][1]:.4f}]" in readme

    # Recall & 95% CI, Precision, Frozen threshold
    assert f"{at_t['recall']:.4f}" in readme or f"{at_t['recall']:.2%}" in readme
    assert f"[{cis['recall_95ci'][0]:.4f}, {cis['recall_95ci'][1]:.4f}]" in readme
    assert f"{at_t['precision']:.4f}" in readme or f"{at_t['precision']:.2%}" in readme
    assert f"{metrics['threshold']:.2f}" in readme


def test_readme_business_impact_and_deciles_match_reports():
    readme = _readme_text()
    impact = json.loads((PROJECT_ROOT / "reports" / "business_impact.json").read_text())["test"]

    assert f"${impact['model_profit_at_frozen_threshold']:,.0f}" in readme
    contact_all = impact["contact_all_profit"]
    contact_all_str = f"-${abs(contact_all):,.0f}" if contact_all < 0 else f"${contact_all:,.0f}"
    assert contact_all_str in readme
    assert f"${impact['oracle_profit']:,.0f}" in readme
    assert f"{impact['pct_of_oracle_profit']:.2f}%" in readme

    deciles = pd.read_csv(PROJECT_ROOT / "reports" / "decile_table.csv")
    oof_top20 = deciles.loc[
        (deciles["split"] == "oof_train") & (deciles["decile"] == 2), "cum_share_churners"
    ].iloc[0] * 100
    test_top20 = deciles.loc[
        (deciles["split"] == "test_report_only") & (deciles["decile"] == 2), "cum_share_churners"
    ].iloc[0] * 100
    assert f"{oof_top20:.1f}%" in readme
    assert f"{test_top20:.1f}%" in readme


def test_readme_segment_numbers_match_reports():
    readme = _readme_text()
    segments = pd.read_csv(PROJECT_ROOT / "reports" / "segments.csv")
    for _, row in segments.iterrows():
        # Verify each segment's size and rounded churn percentage appear in README
        size_token = str(int(row["size"]))
        churn_pct = f"{row['churn_rate'] * 100:.1f}%"
        assert re.search(rf"\b{size_token}\b.*{re.escape(churn_pct)}", readme), (
            f"Missing segment stats ({size_token}, {churn_pct}) for {row['segment']} ({row['split']})"
        )


def test_resume_bullets_numbers_match_reports():
    resume = _resume_text()
    metrics = json.loads((PROJECT_ROOT / "reports" / "metrics.json").read_text())
    impact = json.loads((PROJECT_ROOT / "reports" / "business_impact.json").read_text())["test"]
    deciles = pd.read_csv(PROJECT_ROOT / "reports" / "decile_table.csv")
    sens_grid = pd.read_csv(PROJECT_ROOT / "reports" / "sensitivity_grid.csv")

    cis = metrics["bootstrap_95ci_1000"]
    at_25 = metrics["at_frozen_threshold"]
    at_50 = metrics["at_default_0.5_threshold"]

    # PR-AUC (3 decimals + CI) and ROC-AUC (3 decimals)
    assert f"{metrics['pr_auc']:.3f}" in resume
    assert f"{cis['pr_auc_95ci'][0]:.3f}-{cis['pr_auc_95ci'][1]:.3f}" in resume
    assert f"{metrics['roc_auc']:.3f}" in resume

    # Recall at 0.25 and 0.50, precision at 0.25 and 0.50
    assert f"{at_50['recall'] * 100:.0f}%" in resume
    assert f"{at_25['recall'] * 100:.0f}%" in resume
    assert f"{at_25['precision'] * 100:.0f}%" in resume
    assert f"{at_50['precision'] * 100:.0f}%" in resume

    # Simulated test profit, test row count, and no-outreach baseline
    assert f"${impact['model_profit_at_frozen_threshold']:,.0f}" in resume
    assert f"{metrics['test_rows']:,}" in resume
    assert f"${impact['contact_none_profit']:,.0f}" in resume

    # Top-20% held-out churner capture & lift, and sensitivity scenario count
    test_dec2 = deciles.loc[
        (deciles["split"] == "test_report_only") & (deciles["decile"] == 2)
    ].iloc[0]
    assert f"{test_dec2['cum_share_churners'] * 100:.0f}%" in resume
    assert f"{test_dec2['cum_lift']:.1f}x" in resume
    assert str(len(sens_grid)) in resume


def _fmt_pct1(val: float) -> str:
    pct = Decimal(str(val)) * Decimal("100")
    return f"{pct.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def test_readme_fairness_table_and_insights_match_reports():
    readme = _readme_text()
    fairness = pd.read_csv(PROJECT_ROOT / "reports" / "fairness_table.csv")
    split_labels = {"oof_train_design": "Train OOF", "test_report_only": "Locked Test"}
    for _, row in fairness.iterrows():
        split_txt = split_labels[row["split"]]
        recall_ci = (
            f"{_fmt_pct1(row['recall'])} "
            f"[{_fmt_pct1(row['recall_95ci_low'])}, {_fmt_pct1(row['recall_95ci_high'])}]"
        )
        fpr_ci = (
            f"{_fmt_pct1(row['fpr'])} "
            f"[{_fmt_pct1(row['fpr_95ci_low'])}, {_fmt_pct1(row['fpr_95ci_high'])}]"
        )
        expected_line = (
            f"| {split_txt} | `{row['attribute']}` | {row['group_value']} | {int(row['group_size']):,} | "
            f"{_fmt_pct1(row['actual_churn_rate'])} | {_fmt_pct1(row['share_flagged'])} | "
            f"{recall_ci} | {fpr_ci} | {_fmt_pct1(row['mean_predicted_prob'])} |"
        )
        assert expected_line in readme

    from retainiq.data import load_and_clean

    df = load_and_clean()
    tot_churn_rev = df.loc[df["Churn"] == 1, "MonthlyCharges"].sum()
    mtm_fiber = df.loc[
        (df["Churn"] == 1)
        & (df["Contract"] == "Month-to-month")
        & (df["InternetService"] == "Fiber optic"),
        "MonthlyCharges",
    ].sum()
    mtm_fiber_all = df.loc[
        (df["Contract"] == "Month-to-month")
        & (df["InternetService"] == "Fiber optic")
        & (df["tenure"] < 9),
        "Churn",
    ]
    fiber_all_lt9 = df.loc[
        (df["InternetService"] == "Fiber optic") & (df["tenure"] < 9),
        "Churn",
    ]
    fiber_all_mtm_share = (
        df.loc[
            (df["InternetService"] == "Fiber optic") & (df["tenure"] < 9),
            "Contract",
        ]
        == "Month-to-month"
    ).mean() * 100.0
    insights = _insights_text()
    assert f"${tot_churn_rev:,.2f}/month" in insights
    assert f"${mtm_fiber:,.2f}/month" in insights
    assert f"{100.0 * mtm_fiber / tot_churn_rev:.2f}%" in insights
    assert f"{fiber_all_lt9.mean() * 100:.2f}%" in insights
    assert f"{int(fiber_all_lt9.sum())}" in insights
    assert f"{len(fiber_all_lt9)}" in insights
    assert f"{fiber_all_mtm_share:.2f}%" in insights
    assert f"{mtm_fiber_all.mean() * 100:.2f}%" in insights
    assert f"{int(mtm_fiber_all.sum())}" in insights
    assert f"{len(mtm_fiber_all)}" in insights
    assert "99.7%" in readme
    assert "76.8%" in readme
