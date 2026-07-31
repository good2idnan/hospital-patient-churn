"""Measured model performance, read straight from reports/metrics.json."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ui import figure_path, get_metrics

st.title("Model performance")

metrics = get_metrics()
if not metrics:
    st.warning("No metrics found. Run `python src/train.py` first.", icon=":material/warning:")
    st.stop()

test = metrics["test"]
dataset = metrics["dataset"]
no_skill = metrics["test_no_skill_pr_auc"]
lift = test["pr_auc"] / no_skill

st.caption(
    f"Winner: **{metrics['best_model']}**, selected on validation PR-AUC. The "
    f"{metrics['split']['test']:,}-encounter test split was scored exactly once."
)

st.info(
    f"**PR-AUC is the headline metric here, not ROC-AUC.** Only {no_skill:.1%} of "
    "encounters end in a 30-day readmission, and on a problem that imbalanced "
    "ROC-AUC flatters a model that is not actually useful at any operating point.",
    icon=":material/priority_high:",
)

with st.container(horizontal=True):
    st.metric("PR-AUC", f"{test['pr_auc']:.3f}",
              delta=f"{lift:.2f}x no-skill", delta_color="normal", border=True,
              help=f"Random guessing scores {no_skill:.3f} on this split")
    st.metric("ROC-AUC", f"{test['roc_auc']:.3f}", border=True)
    st.metric("Recall", f"{test['recall']:.1%}", border=True)
    st.metric("Precision", f"{test['precision']:.1%}", border=True)
    st.metric("F1", f"{test['f1']:.3f}", border=True)
    st.metric("Brier score", f"{test['brier']:.4f}",
              help="Calibration error — lower is better", border=True)

with st.container(border=True):
    st.subheader("Candidate comparison")
    st.caption("Validation PR-AUC against the no-skill baseline. Higher is better.")
    comparison = pd.DataFrame([
        {"model": name, "pr_auc": values["pr_auc"], "roc_auc": values["roc_auc"]}
        for name, values in metrics["validation"].items()
    ]).sort_values("pr_auc", ascending=False)

    bars = (
        alt.Chart(comparison)
        .mark_bar(cornerRadius=3, color="#2563eb")
        .encode(
            x=alt.X("pr_auc:Q", title="Validation PR-AUC"),
            y=alt.Y("model:N", sort=comparison["model"].tolist(), title=None),
            tooltip=[alt.Tooltip("model:N", title="Model"),
                     alt.Tooltip("pr_auc:Q", format=".4f", title="PR-AUC"),
                     alt.Tooltip("roc_auc:Q", format=".4f", title="ROC-AUC")],
        )
    )
    baseline = (
        alt.Chart(pd.DataFrame({"x": [dataset["positive_rate"]]}))
        .mark_rule(color="#dc2626", strokeDash=[5, 4], size=2)
        .encode(x="x:Q")
    )
    st.altair_chart((bars + baseline).properties(height=220), width="stretch")
    st.caption("The dashed red line is the no-skill PR-AUC — the positive rate itself.")

    st.dataframe(
        comparison, hide_index=True,
        column_config={
            "model": "Model",
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
        },
    )

if metrics.get("recall_operating_point"):
    point = metrics["recall_operating_point"]
    with st.container(border=True):
        st.subheader("Deployment operating point")
        st.caption(
            "Screening programmes are budgeted by follow-up capacity, so recall is "
            "fixed first and precision is whatever it turns out to be."
        )
        with st.container(horizontal=True):
            st.metric("Target recall", f"{point['target_recall']:.0%}", border=True)
            st.metric("Threshold", f"{point['threshold']:.3f}", border=True)
            st.metric("Achieved recall", f"{point['recall']:.1%}", border=True)
            st.metric("Precision at that point", f"{point['precision']:.1%}", border=True)
        st.caption(
            f"Catching {point['recall']:.0%} of readmissions means roughly "
            f"{1 / point['precision']:.1f} patients enrolled per genuine case prevented."
        )

left, right = st.columns(2)
for filename, title, column in [
    ("roc_pr_curves.png", "ROC and precision-recall curves", left),
    ("confusion_matrix.png", "Confusion matrix", right),
    ("calibration_curve.png", "Calibration", left),
    ("model_comparison.png", "Model comparison", right),
    ("shap_summary.png", "SHAP feature impact", left),
]:
    path = figure_path(filename)
    if path:
        with column, st.container(border=True):
            st.subheader(title)
            st.image(str(path), width="stretch")

with st.container(border=True):
    st.subheader("How the cohort was built")
    for rule in dataset["cohort_rules"]:
        st.markdown(f"- {rule}")
    with st.container(horizontal=True):
        st.metric("Raw encounters", f"{dataset['raw_rows']:,}", border=True)
        st.metric("Modelled encounters", f"{dataset['cohort_rows']:,}", border=True)
        st.metric("Unique patients", f"{dataset['unique_patients']:,}", border=True)
        st.metric("Positive rate", f"{dataset['positive_rate']:.2%}", border=True)
