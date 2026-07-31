"""Shared helpers for the Streamlit app.

Also owns the translation between the friendly choices shown in the form and
the raw coded values the dataset uses (numeric admission IDs, ICD-9 diagnosis
codes), so the page scripts stay declarative.
"""

from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from config import FIGURES, METRICS_PATH
from predict import load_artifact, load_schema
from preprocess import (
    ADMISSION_SOURCE_MAP,
    ADMISSION_TYPE_MAP,
    AGE_ORDER,
    DISCHARGE_GROUP_MAP,
    TOP_SPECIALTIES,
    engineer_features,
)

POSITIVE = "#dc2626"
NEGATIVE = "#2563eb"
ACCENT = "#2563eb"

# One representative raw code per option, so the form can offer clinical
# language while still handing the model a value in the original encoding.
ADMISSION_TYPE_CHOICES = {
    "Emergency": 1, "Urgent": 2, "Elective": 3, "Newborn": 4,
    "Trauma centre": 7, "Not recorded": 6,
}
DISCHARGE_CHOICES = {
    "Discharged home": 1,
    "Home with health service": 6,
    "Transferred to another facility": 3,
    "Left against medical advice": 7,
    "Outpatient services": 12,
    "Not recorded": 18,
}
ADMISSION_SOURCE_CHOICES = {
    "Physician referral": 1, "Clinic referral": 2, "Emergency room": 7,
    "Transfer from another hospital": 4, "Transfer from care facility": 5,
    "Not recorded": 17,
}
# ICD-9 codes chosen to land in the intended chapter of the grouping function.
DIAGNOSIS_CHOICES = {
    "Circulatory (heart, vascular)": "428",
    "Diabetes": "250.02",
    "Respiratory": "486",
    "Digestive": "550",
    "Genitourinary": "590",
    "Musculoskeletal": "715",
    "Neoplasms": "199",
    "Injury / poisoning": "850",
    "Other": "V57",
}
GLUCOSE_CHOICES = ["NotMeasured", "Norm", ">200", ">300"]
A1C_CHOICES = ["NotMeasured", "Norm", ">7", ">8"]
DRUG_CHOICES = ["No", "Steady", "Up", "Down"]
KEY_DRUGS = ["metformin", "insulin", "glipizide", "glyburide",
             "pioglitazone", "rosiglitazone", "glimepiride", "repaglinide"]


@st.cache_resource(show_spinner="Loading model...")
def get_artifact() -> dict:
    return load_artifact()


@st.cache_resource
def get_schema() -> dict:
    return load_schema()


@st.cache_data
def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def figure_path(name: str):
    path = FIGURES / name
    return path if path.exists() else None


def risk_summary(result: dict) -> None:
    probability = result["probability"]
    colour_map = {"High": "red", "Elevated": "orange", "Moderate": "blue", "Low": "green"}

    with st.container(border=True):
        left, right = st.columns([1, 1.6], vertical_alignment="center")
        with left:
            st.metric("30-day readmission risk", f"{probability:.1%}")
            st.progress(min(probability, 1.0))
        with right:
            st.badge(f"{result['risk_band']} risk",
                     color=colour_map.get(result["risk_band"], "blue"),
                     icon=":material/local_hospital:")
            st.markdown(f"**{result['recommended_action']}**")
            st.caption(
                f"Model: {result['model']} · flagging threshold "
                f"{result['threshold']:.3f} · "
                f"{'flagged for intervention' if result['flagged'] else 'not flagged'}"
            )


@st.cache_resource
def _explainer():
    import shap

    model = get_artifact()["pipeline"].named_steps["model"]
    try:
        return shap.TreeExplainer(model)
    except Exception:  # noqa: BLE001
        return None


def shap_contributions(record: dict, top_n: int = 12) -> pd.DataFrame | None:
    explainer = _explainer()
    if explainer is None:
        return None

    preprocessor = get_artifact()["pipeline"].named_steps["preprocessor"]
    features = engineer_features(pd.DataFrame([record]))
    transformed = preprocessor.transform(features)
    names = preprocessor.get_feature_names_out()

    try:
        values = np.asarray(explainer.shap_values(pd.DataFrame(transformed, columns=names)))
    except Exception:  # noqa: BLE001
        return None

    if values.ndim == 3:
        values = values[:, :, 1]
    values = values.reshape(-1)

    frame = pd.DataFrame({
        "feature": [str(n) for n in names],
        "contribution": values.astype(float),
        "encoded_value": np.asarray(transformed).reshape(-1).astype(float),
    })
    frame["magnitude"] = frame["contribution"].abs()
    frame = frame.nlargest(top_n, "magnitude").sort_values("contribution")
    frame["direction"] = np.where(frame["contribution"] >= 0, "Increases risk", "Reduces risk")
    return frame


def contribution_chart(frame: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("contribution:Q", title="Effect on predicted risk (log-odds)"),
            y=alt.Y("feature:N", sort=None, title=None),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["Increases risk", "Reduces risk"],
                                range=[POSITIVE, NEGATIVE]),
                legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("feature:N", title="Feature"),
                     alt.Tooltip("encoded_value:Q", format=".2f", title="Encoded value"),
                     alt.Tooltip("contribution:Q", format="+.4f", title="Contribution")],
        )
        .properties(height=max(260, 26 * len(frame)))
    )


def base_record() -> dict:
    """Every raw column the featurizer reads, with clinically neutral defaults.

    The form only surfaces the fields worth asking about; the remaining fifteen
    rarely-prescribed drugs stay at "No" but still feed the medication counts.
    """
    from predict import example_record

    return dict(example_record())


def sample_csv() -> bytes:
    from predict import example_record

    rows = []
    for inpatient, hospital_days, discharge in [
        (4, 9, 3), (0, 2, 1), (7, 13, 3), (1, 4, 1), (2, 6, 6),
    ]:
        record = dict(example_record())
        record.update({"number_inpatient": inpatient, "time_in_hospital": hospital_days,
                       "discharge_disposition_id": discharge})
        rows.append(record)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def validate_upload(frame: pd.DataFrame) -> pd.DataFrame:
    """Confirm an uploaded CSV carries every raw column the featurizer reads."""
    required = set(base_record())
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            "The uploaded file is missing required columns: " + ", ".join(missing[:12])
            + (f" (+{len(missing) - 12} more)" if len(missing) > 12 else "")
        )
    return frame


__all__ = [
    "A1C_CHOICES", "ADMISSION_SOURCE_CHOICES", "ADMISSION_TYPE_CHOICES", "AGE_ORDER",
    "DIAGNOSIS_CHOICES", "DISCHARGE_CHOICES", "DRUG_CHOICES", "GLUCOSE_CHOICES",
    "KEY_DRUGS", "TOP_SPECIALTIES", "base_record", "contribution_chart", "figure_path",
    "get_artifact", "get_metrics", "get_schema", "risk_summary", "sample_csv",
    "shap_contributions", "validate_upload",
]
