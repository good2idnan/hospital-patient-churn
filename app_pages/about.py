"""Project background, methodology and an honest account of the limitations."""

from __future__ import annotations

import streamlit as st

from ui import get_metrics

st.title("About this project")

metrics = get_metrics()
dataset = metrics.get("dataset", {})
test = metrics.get("test", {})

st.markdown(
    "This app predicts **unplanned readmission within 30 days of discharge** — the "
    "patient a hospital failed to keep well. Early readmission carries both a "
    "clinical cost and, under programmes like the US Hospital Readmissions Reduction "
    "Program, a direct financial penalty."
)

with st.container(border=True):
    st.subheader("Dataset")
    st.markdown(
        "**Diabetes 130-US Hospitals, 1999-2008** — ten years of clinical care across "
        "130 hospitals and integrated delivery networks."
    )
    with st.container(horizontal=True):
        st.metric("Raw encounters", f"{dataset.get('raw_rows', 0):,}", border=True)
        st.metric("Modelled", f"{dataset.get('cohort_rows', 0):,}", border=True)
        st.metric("Unique patients", f"{dataset.get('unique_patients', 0):,}", border=True)
        st.metric("Features", dataset.get("features", 0), border=True)
    st.link_button(
        "View dataset at UCI",
        "https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008",
        icon=":material/open_in_new:",
    )

with st.container(border=True):
    st.subheader("Two corrections most public notebooks skip")
    st.markdown(
        """
        Both of these inflate reported scores when omitted, which is why headline
        numbers on this dataset are often much higher than what is achievable.

        **1. Patients who cannot be readmitted.** Discharge dispositions 11, 13, 14,
        19, 20 and 21 mean the patient died or entered hospice. They cannot be
        readmitted, so labelling them "no readmission" teaches the model that a
        structurally impossible outcome is a negative case. 2,423 encounters removed.

        **2. The same patient appearing in train and test.** A single `patient_nbr`
        can span dozens of encounters. Splitting on rows puts the same person on both
        sides and the model recognises them rather than generalising. Splitting is
        done with `GroupShuffleSplit` on `patient_nbr`, and training asserts zero
        overlap between the three splits before it will proceed.
        """
    )
    st.caption(
        "Collapsing each patient to their first encounter is the other common fix. "
        "It works, but discards the prior-admission history that carries most of the "
        "signal — measured here, it cost 0.03 ROC-AUC and 42% of the rows."
    )

with st.container(border=True):
    st.subheader("Results in context")
    if test:
        no_skill = metrics.get("test_no_skill_pr_auc", 0)
        st.markdown(
            f"""
            The model scores **{test['pr_auc']:.3f} PR-AUC** against a no-skill
            baseline of **{no_skill:.3f}** — a **{test['pr_auc'] / no_skill:.2f}x lift**
            — and **{test['roc_auc']:.3f} ROC-AUC**.

            That ROC-AUC is in line with the published literature on this dataset,
            which generally lands between 0.63 and 0.70. Thirty-day readmission
            depends heavily on factors no administrative record captures: housing,
            social support, medication adherence, follow-up access.
            """
        )
    st.caption(
        "A calibrated model at 0.68 that is honest about its limits is more useful "
        "than a 0.95 produced by leaking patients across the split."
    )

with st.container(border=True):
    st.subheader("Limitations")
    st.markdown(
        """
        - **Every patient here is diabetic.** The cohort is diabetes-related
          admissions only, so it does not generalise to a general medical population.
        - **The data is from 1999-2008.** Care pathways, readmission policy and
          coding practice have all changed since.
        - **Only in-network readmissions are visible.** A patient readmitted to a
          hospital outside these 130 appears as a negative case.
        - **Precision is low by construction.** At the deployment operating point
          most flagged patients will not be readmitted; the model is for allocating
          scarce follow-up capacity, not for making decisions about individuals.
        - **Not validated for clinical use.** This is a demonstration of method.
        """
    )

with st.container(border=True):
    st.subheader("Reproduce it")
    st.code(
        "pip install -r requirements.txt\n"
        "python src/download_data.py\n"
        "python src/train.py\n"
        "python src/evaluate.py\n"
        "pytest tests/ -q\n"
        "streamlit run app.py",
        language="bash",
    )
    st.caption(
        "`evaluate.py` reloads the saved model from disk and re-scores the held-out "
        "split, confirming the artefact reproduces the reported numbers exactly."
    )
