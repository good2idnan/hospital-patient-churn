"""Central configuration and path handling for the Hospital Patient Churn project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _directory in (DATA_RAW, DATA_PROCESSED, MODELS, FIGURES):
    _directory.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_RAW / "diabetic_data.csv"
MODEL_PATH = MODELS / "churn_pipeline.joblib"
SCHEMA_PATH = MODELS / "feature_schema.json"
METRICS_PATH = REPORTS / "metrics.json"

RANDOM_STATE = 42

# Verified against the live sources on 2026-07-31.
EXPECTED_RAW_ROWS = 101_766
EXPECTED_RAW_COLS = 50

# UCI serves the file unauthenticated; Kaggle is a zip mirror of the same data.
PRIMARY_URL = "https://archive.ics.uci.edu/static/public/296/data.csv"
FALLBACK_URL = "https://www.kaggle.com/api/v1/datasets/download/brandao/diabetes"

TARGET_RAW = "readmitted"
TARGET = "readmitted_within_30d"

# Patients who died or entered hospice cannot be readmitted. Keeping these rows
# would label a structurally impossible outcome as a negative case.
NON_READMITTABLE_DISCHARGES = {11, 13, 14, 19, 20, 21}

# Constant across every row in the dataset, so they carry no signal.
CONSTANT_DRUG_COLUMNS = ["examide", "citoglipton"]

ALL_DRUG_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

# The eight drugs that are actually prescribed often enough to vary. The
# remaining fifteen are folded into the n_meds_active / n_med_changes counts.
KEY_DRUG_COLUMNS = [
    "metformin", "repaglinide", "glimepiride", "glipizide",
    "glyburide", "pioglitazone", "rosiglitazone", "insulin",
]

NUMERIC_RAW_COLUMNS = [
    "encounter_id", "patient_nbr", "admission_type_id",
    "discharge_disposition_id", "admission_source_id", "time_in_hospital",
    "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses",
]

NUMERIC_FEATURES = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses", "age_ordinal",
    "total_prior_visits", "service_utilization", "n_meds_active",
    "n_med_changes",
]

CATEGORICAL_FEATURES = [
    "race", "gender", "admission_type", "discharge_group", "admission_source",
    "medical_specialty_group", "payer_group", "max_glu_serum", "A1Cresult",
    "change", "diabetesMed", "diag_1_group", "diag_2_group", "diag_3_group",
] + KEY_DRUG_COLUMNS

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
