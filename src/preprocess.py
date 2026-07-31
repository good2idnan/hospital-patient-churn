"""Cleaning, label construction and feature engineering.

Two distinct stages live here, and the split matters:

``clean_frame``       Cohort-level operations that only make sense on the full
                      training table (dropping impossible outcomes, collapsing
                      repeat patients). Never called at inference time.

``engineer_features`` Purely row-wise transformations. Identical behaviour for
                      one patient or a hundred thousand, so the Streamlit app
                      and the training script share it verbatim.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import (
    ALL_DRUG_COLUMNS,
    CATEGORICAL_FEATURES,
    CONSTANT_DRUG_COLUMNS,
    FEATURES,
    NON_READMITTABLE_DISCHARGES,
    NUMERIC_RAW_COLUMNS,
    RAW_CSV,
    SCHEMA_PATH,
    TARGET,
    TARGET_RAW,
)

MISSING_TOKENS = ["?", "NaN", "nan", "None", "NULL", "null", ""]

ADMISSION_TYPE_MAP = {
    1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn", 7: "Trauma",
    5: "Unknown", 6: "Unknown", 8: "Unknown",
}

DISCHARGE_GROUP_MAP = {
    1: "Home",
    6: "HomeHealth", 8: "HomeHealth",
    7: "AgainstMedicalAdvice",
    2: "Transferred", 3: "Transferred", 4: "Transferred", 5: "Transferred",
    9: "Transferred", 10: "Transferred", 15: "Transferred", 16: "Transferred",
    17: "Transferred", 22: "Transferred", 23: "Transferred", 24: "Transferred",
    27: "Transferred", 28: "Transferred", 29: "Transferred", 30: "Transferred",
    12: "Other",
    18: "Unknown", 25: "Unknown", 26: "Unknown",
}

ADMISSION_SOURCE_MAP = {
    1: "Referral", 2: "Referral", 3: "Referral",
    7: "EmergencyRoom",
    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
    18: "Transfer", 19: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
    8: "Other", 11: "Other", 12: "Other", 13: "Other", 14: "Other",
    23: "Other", 24: "Other",
    9: "Unknown", 15: "Unknown", 17: "Unknown", 20: "Unknown", 21: "Unknown",
}

# The fifteen most frequent specialties; everything else collapses to "Other"
# so the one-hot encoding does not explode across 73 sparse levels.
TOP_SPECIALTIES = [
    "InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice",
    "Cardiology", "Surgery-General", "Nephrology", "Orthopedics",
    "Orthopedics-Reconstructive", "Radiologist", "Pulmonology", "Psychiatry",
    "Urology", "ObstetricsandGynecology", "Surgery-Cardiovascular/Thoracic",
    "Gastroenterology",
]

AGE_ORDER = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]
AGE_TO_ORDINAL = {bucket: index for index, bucket in enumerate(AGE_ORDER)}


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV as strings, then normalise missing-value tokens.

    UCI encodes missing values as the literal string ``NaN`` while the Kaggle
    mirror uses ``?``. Reading everything as text and normalising explicitly
    makes the pipeline behave identically whichever source was used.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    frame = frame.replace({token: None for token in MISSING_TOKENS if token != "None"})

    # "None" in these two columns means "the lab test was not ordered", which is
    # genuine information rather than a missing value.
    for column in ("max_glu_serum", "A1Cresult"):
        frame[column] = frame[column].replace({None: "NotMeasured"}).fillna("NotMeasured")

    for column in NUMERIC_RAW_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame


def _icd9_group(code) -> str:
    """Collapse an ICD-9 diagnosis code into a broad clinical chapter.

    Follows the grouping used by Strack et al. (2014), the paper that
    originally published this dataset.
    """
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "Missing"
    text = str(code).strip()
    if not text or text.lower() in {"nan", "none", "?"}:
        return "Missing"
    # V-codes (supplementary) and E-codes (external causes) have no numeric range.
    if text[0] in {"V", "v", "E", "e"}:
        return "Other"
    try:
        value = float(text)
    except ValueError:
        return "Other"

    if 250 <= value < 251:
        return "Diabetes"
    if (390 <= value <= 459) or int(value) == 785:
        return "Circulatory"
    if (460 <= value <= 519) or int(value) == 786:
        return "Respiratory"
    if (520 <= value <= 579) or int(value) == 787:
        return "Digestive"
    if 800 <= value <= 999:
        return "Injury"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if (580 <= value <= 629) or int(value) == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other"


def clean_frame(frame: pd.DataFrame, dedupe_patients: bool = False) -> pd.DataFrame:
    """Build the modelling cohort. Training-time only.

    Removes the structurally impossible outcomes that most public notebooks on
    this dataset leave in, which silently corrupts the label.

    ``dedupe_patients`` collapses each patient to their first encounter. That
    is one way to stop a patient spanning train and test, but it also discards
    the prior-admission history that carries much of the real signal. The
    training script instead keeps every encounter and splits on ``patient_nbr``
    with GroupShuffleSplit, which prevents the same leakage while retaining
    roughly 42% more rows. The flag is kept so the stricter cohort can be
    reproduced for comparison.
    """
    original_rows = len(frame)

    # A patient who died or went to hospice cannot be readmitted. Leaving these
    # rows in labels a structurally impossible outcome as "no churn".
    frame = frame[~frame["discharge_disposition_id"].isin(NON_READMITTABLE_DISCHARGES)]
    after_discharge = len(frame)

    if dedupe_patients:
        frame = frame.sort_values("encounter_id").drop_duplicates(
            subset="patient_nbr", keep="first"
        )

    # Three rows carry an unusable gender value.
    frame = frame[frame["gender"].isin(["Male", "Female"])]

    frame = frame.drop(columns=CONSTANT_DRUG_COLUMNS + ["weight"], errors="ignore")

    print(
        f"  cohort: {original_rows:,} raw"
        f" -> {after_discharge:,} after removing non-readmittable discharges"
        f" -> {len(frame):,} final"
        f"  ({frame['patient_nbr'].nunique():,} unique patients)"
    )
    return frame.reset_index(drop=True)


def add_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Binarise the three-level outcome into early readmission (the churn event).

    ``>30`` is grouped with ``NO`` because only readmission inside the 30-day
    window carries the clinical and financial penalty this model targets.
    """
    frame = frame.copy()
    frame[TARGET] = (frame[TARGET_RAW] == "<30").astype(int)
    return frame


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-wise feature construction, shared by training and inference."""
    output = pd.DataFrame(index=frame.index)

    passthrough = [
        "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency",
        "number_inpatient", "number_diagnoses",
    ]
    for column in passthrough:
        output[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)

    output["age_ordinal"] = frame["age"].map(AGE_TO_ORDINAL).fillna(-1).astype(int)

    # Prior-utilisation signal: how heavily this patient already uses the system.
    output["total_prior_visits"] = (
        output["number_outpatient"] + output["number_emergency"] + output["number_inpatient"]
    )
    output["service_utilization"] = (
        output["total_prior_visits"] + output["num_procedures"] + output["time_in_hospital"]
    )

    drugs_present = [c for c in ALL_DRUG_COLUMNS if c in frame.columns]
    drug_frame = frame[drugs_present].fillna("No")
    output["n_meds_active"] = (drug_frame != "No").sum(axis=1)
    output["n_med_changes"] = drug_frame.isin(["Up", "Down"]).sum(axis=1)

    output["race"] = frame["race"].fillna("Unknown")
    output["gender"] = frame["gender"].fillna("Unknown")

    admission_type = pd.to_numeric(frame["admission_type_id"], errors="coerce")
    output["admission_type"] = admission_type.map(ADMISSION_TYPE_MAP).fillna("Unknown")

    discharge = pd.to_numeric(frame["discharge_disposition_id"], errors="coerce")
    output["discharge_group"] = discharge.map(DISCHARGE_GROUP_MAP).fillna("Other")

    source = pd.to_numeric(frame["admission_source_id"], errors="coerce")
    output["admission_source"] = source.map(ADMISSION_SOURCE_MAP).fillna("Unknown")

    specialty = frame["medical_specialty"].fillna("Unknown")
    output["medical_specialty_group"] = np.where(
        specialty.isin(TOP_SPECIALTIES + ["Unknown"]), specialty, "Other"
    )

    output["payer_group"] = frame["payer_code"].fillna("Unknown")

    for column in ("max_glu_serum", "A1Cresult"):
        output[column] = frame[column].fillna("NotMeasured")
    for column in ("change", "diabetesMed"):
        output[column] = frame[column].fillna("No")

    for index in (1, 2, 3):
        output[f"diag_{index}_group"] = frame[f"diag_{index}"].map(_icd9_group)

    for drug in [c for c in CATEGORICAL_FEATURES if c in ALL_DRUG_COLUMNS]:
        output[drug] = frame[drug].fillna("No") if drug in frame.columns else "No"

    return output[FEATURES]


def build_schema(features: pd.DataFrame) -> dict:
    """Record every categorical level and numeric range for the UI to consume.

    Saving this alongside the model lets the Streamlit form offer exactly the
    values the encoder was fitted on, instead of hard-coding them twice.
    """
    schema = {"categorical": {}, "numeric": {}}
    for column in CATEGORICAL_FEATURES:
        schema["categorical"][column] = sorted(features[column].astype(str).unique().tolist())
    for column in features.columns.difference(CATEGORICAL_FEATURES):
        series = features[column]
        schema["numeric"][column] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": round(float(series.mean()), 3),
        }
    return schema


def prepare(path=RAW_CSV, save_schema: bool = False, dedupe_patients: bool = False):
    """Full training-time path: raw CSV to (features, target, patient groups).

    The third return value is the ``patient_nbr`` series, which the training
    script uses as the grouping key so no patient appears in two splits.
    """
    raw = load_raw(path)
    cohort = add_target(clean_frame(raw, dedupe_patients=dedupe_patients))
    features = engineer_features(cohort)
    target = cohort[TARGET]
    groups = cohort["patient_nbr"]

    if save_schema:
        SCHEMA_PATH.write_text(json.dumps(build_schema(features), indent=2), encoding="utf-8")
        print(f"  schema written to {SCHEMA_PATH.name}")

    return features, target, groups


def make_splits(X: pd.DataFrame, y: pd.Series, groups: pd.Series, random_state: int = 42):
    """Deterministic 70/15/15 split on patient_nbr.

    Lives here rather than in ``train.py`` so ``evaluate.py`` reconstructs
    byte-identical splits and genuinely re-scores the same held-out patients.
    """
    from sklearn.model_selection import GroupShuffleSplit

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    train_index, hold_index = next(splitter.split(X, y, groups=groups))
    groups_hold = groups.iloc[hold_index]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    val_index, test_index = next(splitter.split(X.iloc[hold_index], y.iloc[hold_index],
                                                groups=groups_hold))

    return {
        "train": (X.iloc[train_index], y.iloc[train_index], groups.iloc[train_index]),
        "val": (X.iloc[hold_index].iloc[val_index], y.iloc[hold_index].iloc[val_index],
                groups_hold.iloc[val_index]),
        "test": (X.iloc[hold_index].iloc[test_index], y.iloc[hold_index].iloc[test_index],
                 groups_hold.iloc[test_index]),
    }


if __name__ == "__main__":
    X, y, patient_groups = prepare(save_schema=True)
    print(f"\nFeature matrix: {X.shape}")
    print(f"Positive rate:  {y.mean():.4%}  ({int(y.sum()):,} early readmissions)")
    print(f"Unique patients: {patient_groups.nunique():,}")
    print(f"Nulls in features: {int(X.isna().sum().sum())}")
