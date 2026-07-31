"""Inference entry point shared by the CLI, the tests and the Streamlit app.

Everything downstream of training goes through here, so feature engineering is
defined in exactly one place and the UI can never drift out of sync with the
transformations the model was fitted on.
"""

from __future__ import annotations

import functools
import json

import pandas as pd

from config import MODEL_PATH, SCHEMA_PATH
from preprocess import engineer_features

RISK_BANDS = [
    (0.30, "High", "#dc2626", "Enrol in the 30-day transitional care programme"),
    (0.18, "Elevated", "#f59e0b", "Schedule a follow-up call within 72 hours"),
    (0.10, "Moderate", "#3b82f6", "Standard discharge plus medication reconciliation"),
    (0.00, "Low", "#10b981", "Routine discharge"),
]


@functools.lru_cache(maxsize=1)
def load_artifact() -> dict:
    """Load the trained bundle once and reuse it across calls."""
    import joblib

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model at {MODEL_PATH}. Run `python src/train.py` first."
        )
    return joblib.load(MODEL_PATH)


@functools.lru_cache(maxsize=1)
def load_schema() -> dict:
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"No schema at {SCHEMA_PATH}. Run `python src/train.py` first."
        )
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def risk_band(probability: float) -> tuple[str, str, str]:
    """Map a probability onto a clinically actionable tier."""
    for floor, label, colour, action in RISK_BANDS:
        if probability >= floor:
            return label, colour, action
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2], RISK_BANDS[-1][3]


def predict_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Score a frame of raw-schema encounters.

    ``raw`` uses the original column names (race, age, diag_1, insulin, ...).
    Feature engineering is applied here, so callers never touch it.
    """
    artifact = load_artifact()
    features = engineer_features(raw)
    probabilities = artifact["pipeline"].predict_proba(features)[:, 1]
    threshold = artifact["threshold"]

    result = pd.DataFrame(index=raw.index)
    result["readmission_probability"] = probabilities
    result["flagged"] = (probabilities >= threshold).astype(int)
    bands = [risk_band(p) for p in probabilities]
    result["risk_band"] = [b[0] for b in bands]
    result["recommended_action"] = [b[2] for b in bands]
    return result


def predict_one(record: dict) -> dict:
    """Score a single encounter supplied as a plain dict."""
    frame = pd.DataFrame([record])
    scored = predict_frame(frame).iloc[0]
    artifact = load_artifact()
    label, colour, action = risk_band(float(scored["readmission_probability"]))
    return {
        "probability": float(scored["readmission_probability"]),
        "flagged": bool(scored["flagged"]),
        "risk_band": label,
        "colour": colour,
        "recommended_action": action,
        "threshold": float(artifact["threshold"]),
        "model": artifact["model_name"],
    }


def example_record() -> dict:
    """A realistic high-utilisation encounter, used by the tests and the demo."""
    return {
        "race": "Caucasian", "gender": "Female", "age": "[70-80)",
        "admission_type_id": 1, "discharge_disposition_id": 3, "admission_source_id": 7,
        "time_in_hospital": 9, "payer_code": "MC", "medical_specialty": "InternalMedicine",
        "num_lab_procedures": 62, "num_procedures": 2, "num_medications": 24,
        "number_outpatient": 1, "number_emergency": 2, "number_inpatient": 4,
        "diag_1": "428", "diag_2": "250.02", "diag_3": "401",
        "number_diagnoses": 9, "max_glu_serum": "NotMeasured", "A1Cresult": ">8",
        "metformin": "No", "repaglinide": "No", "glimepiride": "No", "glipizide": "Steady",
        "glyburide": "No", "pioglitazone": "No", "rosiglitazone": "No", "insulin": "Up",
        "nateglinide": "No", "chlorpropamide": "No", "acetohexamide": "No",
        "tolbutamide": "No", "acarbose": "No", "miglitol": "No", "troglitazone": "No",
        "tolazamide": "No", "glyburide-metformin": "No", "glipizide-metformin": "No",
        "glimepiride-pioglitazone": "No", "metformin-rosiglitazone": "No",
        "metformin-pioglitazone": "No", "change": "Ch", "diabetesMed": "Yes",
    }


if __name__ == "__main__":
    outcome = predict_one(example_record())
    print(f"Model:        {outcome['model']}")
    print(f"Probability:  {outcome['probability']:.4f}")
    print(f"Risk band:    {outcome['risk_band']}")
    print(f"Flagged:      {outcome['flagged']} (threshold {outcome['threshold']:.4f})")
    print(f"Action:       {outcome['recommended_action']}")
