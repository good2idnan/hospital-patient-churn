"""Single-encounter readmission risk at the point of discharge."""

from __future__ import annotations

import streamlit as st

from predict import predict_one
from ui import (
    A1C_CHOICES,
    ADMISSION_SOURCE_CHOICES,
    ADMISSION_TYPE_CHOICES,
    AGE_ORDER,
    DIAGNOSIS_CHOICES,
    DISCHARGE_CHOICES,
    DRUG_CHOICES,
    GLUCOSE_CHOICES,
    KEY_DRUGS,
    TOP_SPECIALTIES,
    base_record,
    contribution_chart,
    get_schema,
    risk_summary,
    shap_contributions,
)

st.title("Discharge risk")
st.caption(
    "Score a single encounter at the point of discharge to decide whether the "
    "patient should enter a transitional care programme."
)

record = base_record()
schema = get_schema()


def _reverse(choices: dict, value):
    """Find the friendly label whose code matches the default record."""
    for label, code in choices.items():
        if code == value:
            return label
    return next(iter(choices))


with st.sidebar:
    st.subheader("Encounter details")

    with st.form("encounter", border=False):
        st.markdown("**Demographics**")
        record["age"] = st.selectbox("Age band", AGE_ORDER, index=AGE_ORDER.index("[70-80)"))
        record["race"] = st.selectbox(
            "Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"])
        record["gender"] = st.selectbox("Gender", ["Female", "Male"])

        st.markdown("**Admission**")
        record["admission_type_id"] = ADMISSION_TYPE_CHOICES[
            st.selectbox("Admission type", list(ADMISSION_TYPE_CHOICES))]
        record["admission_source_id"] = ADMISSION_SOURCE_CHOICES[
            st.selectbox("Admission source", list(ADMISSION_SOURCE_CHOICES),
                         index=list(ADMISSION_SOURCE_CHOICES).index("Emergency room"))]
        record["discharge_disposition_id"] = DISCHARGE_CHOICES[
            st.selectbox("Discharge disposition", list(DISCHARGE_CHOICES))]
        record["medical_specialty"] = st.selectbox(
            "Admitting specialty", ["Unknown"] + TOP_SPECIALTIES)
        record["time_in_hospital"] = st.slider("Length of stay (days)", 1, 14, 9)

        st.markdown("**Prior utilisation**")
        st.caption("Visits by this patient in the year before this admission.")
        record["number_inpatient"] = st.slider("Prior inpatient admissions", 0, 21, 4)
        record["number_emergency"] = st.slider("Prior emergency visits", 0, 20, 2)
        record["number_outpatient"] = st.slider("Prior outpatient visits", 0, 40, 1)

        st.markdown("**This admission**")
        record["num_lab_procedures"] = st.slider("Lab procedures", 0, 132, 62)
        record["num_procedures"] = st.slider("Non-lab procedures", 0, 6, 2)
        record["num_medications"] = st.slider("Distinct medications", 1, 81, 24)
        record["number_diagnoses"] = st.slider("Diagnoses recorded", 1, 16, 9)

        st.markdown("**Diagnoses**")
        for index, label in enumerate(["Primary", "Secondary", "Additional"], start=1):
            choice = st.selectbox(f"{label} diagnosis", list(DIAGNOSIS_CHOICES),
                                  key=f"diag_choice_{index}")
            record[f"diag_{index}"] = DIAGNOSIS_CHOICES[choice]

        st.markdown("**Labs and medication**")
        record["A1Cresult"] = st.selectbox("HbA1c result", A1C_CHOICES,
                                           index=A1C_CHOICES.index(">8"))
        record["max_glu_serum"] = st.selectbox("Max glucose serum", GLUCOSE_CHOICES)
        record["diabetesMed"] = st.selectbox("On diabetes medication", ["Yes", "No"])
        record["change"] = st.selectbox(
            "Medication changed this stay", ["Ch", "No"],
            format_func=lambda v: "Yes" if v == "Ch" else "No")

        with st.expander("Individual drugs", icon=":material/medication:"):
            for drug in KEY_DRUGS:
                record[drug] = st.selectbox(
                    drug.capitalize(), DRUG_CHOICES,
                    index=DRUG_CHOICES.index(record.get(drug, "No")), key=f"drug_{drug}")

        st.form_submit_button("Score encounter", icon=":material/play_arrow:",
                              width="stretch", type="primary")

result = predict_one(record)
risk_summary(result)

left, right = st.columns([1.3, 1])

with left:
    with st.container(border=True):
        st.subheader("Why this score")
        st.caption(
            "SHAP decomposition of this single prediction. Bars to the right push "
            "the risk up; bars to the left pull it down."
        )
        contributions = shap_contributions(record)
        if contributions is None or contributions.empty:
            st.caption("Per-encounter attribution is unavailable for the selected model.")
        else:
            st.altair_chart(contribution_chart(contributions), width="stretch")

with right:
    with st.container(border=True):
        st.subheader("Reading this number")
        st.markdown(
            f"""
            The cohort's overall 30-day readmission rate is about **11.3%**. This
            patient sits at **{result['probability']:.1%}**, which is
            **{result['probability'] / 0.113:.1f}x** the base rate.

            The flagging threshold of **{result['threshold']:.3f}** was tuned on a
            validation split to maximise F1 — not chosen by hand, and never tuned
            on the test data.
            """
        )
        st.caption(
            "Readmission is genuinely hard to predict. Treat this as a triage "
            "signal for allocating limited follow-up capacity, not a verdict."
        )

    with st.container(border=True):
        st.subheader("Prior utilisation")
        total = (record["number_inpatient"] + record["number_emergency"]
                 + record["number_outpatient"])
        with st.container(horizontal=True):
            st.metric("Inpatient", record["number_inpatient"], border=True)
            st.metric("Emergency", record["number_emergency"], border=True)
            st.metric("Total prior visits", total, border=True)
        st.caption(
            "Prior inpatient admissions are consistently the strongest single "
            "predictor in this model."
        )

with st.expander("Raw record sent to the model", icon=":material/data_object:"):
    st.json(record)
