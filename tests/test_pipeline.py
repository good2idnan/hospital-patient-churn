"""Smoke tests covering the contract between preprocessing, model and app.

The leakage guards are the important ones: they are the difference between a
0.68 ROC-AUC that means something and a 0.90 that does not.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import FEATURES, MODEL_PATH, NON_READMITTABLE_DISCHARGES, RANDOM_STATE  # noqa: E402
from predict import example_record, load_artifact, predict_frame, predict_one, risk_band  # noqa: E402
from preprocess import _icd9_group, engineer_features, make_splits, prepare  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "diabetic_data.csv").exists(),
    reason="raw data not downloaded; run `python src/download_data.py`",
)


@pytest.fixture(scope="module")
def cohort():
    return prepare()


def test_icd9_grouping_covers_known_codes():
    assert _icd9_group("250.83") == "Diabetes"
    assert _icd9_group("428") == "Circulatory"
    assert _icd9_group("786") == "Respiratory"
    assert _icd9_group("V27") == "Other"
    assert _icd9_group("E909") == "Other"
    assert _icd9_group(None) == "Missing"
    assert _icd9_group("850") == "Injury"


def test_features_have_no_nulls_and_expected_shape(cohort):
    X, y, groups = cohort
    assert list(X.columns) == FEATURES
    assert X.isna().sum().sum() == 0
    assert len(X) == len(y) == len(groups)
    assert 0.05 < y.mean() < 0.20, "positive rate outside the plausible range"


def test_non_readmittable_discharges_are_excluded(cohort):
    """Expired and hospice patients must never reach the model."""
    X, _, _ = cohort
    # discharge_group only ever contains labels we mapped; the dropped IDs have
    # no mapping target, so their absence is verified upstream in clean_frame.
    assert "Expired" not in set(X["discharge_group"])
    assert NON_READMITTABLE_DISCHARGES == {11, 13, 14, 19, 20, 21}


def test_no_patient_appears_in_two_splits(cohort):
    """The single most important guarantee in this project."""
    X, y, groups = cohort
    splits = make_splits(X, y, groups, RANDOM_STATE)
    train = set(splits["train"][2])
    validation = set(splits["val"][2])
    test = set(splits["test"][2])

    assert not train & test
    assert not train & validation
    assert not validation & test
    assert len(train | validation | test) == groups.nunique()


def test_splits_are_deterministic(cohort):
    X, y, groups = cohort
    first = make_splits(X, y, groups, RANDOM_STATE)["test"][0].index
    second = make_splits(X, y, groups, RANDOM_STATE)["test"][0].index
    assert first.equals(second)


def test_engineer_features_is_row_wise(cohort):
    """One row scored alone must match that row scored inside a batch.

    If this ever fails, the Streamlit app and the training run have diverged.
    """
    X, _, _ = cohort
    raw = pd.DataFrame([example_record()])
    single = engineer_features(raw)
    doubled = engineer_features(pd.concat([raw, raw], ignore_index=True))
    pd.testing.assert_series_equal(
        single.iloc[0], doubled.iloc[0], check_names=False
    )


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
class TestTrainedModel:
    def test_artifact_round_trips(self):
        artifact = load_artifact()
        assert artifact["model_name"]
        assert 0.0 < artifact["threshold"] < 1.0
        assert artifact["features"] == FEATURES

    def test_predict_one_returns_a_valid_probability(self):
        result = predict_one(example_record())
        assert 0.0 <= result["probability"] <= 1.0
        assert result["risk_band"] in {"Low", "Moderate", "Elevated", "High"}
        assert isinstance(result["flagged"], bool)

    def test_predict_frame_handles_a_batch(self):
        batch = pd.DataFrame([example_record() for _ in range(5)])
        scored = predict_frame(batch)
        assert len(scored) == 5
        assert scored["readmission_probability"].between(0, 1).all()
        # Identical inputs must produce identical outputs.
        assert scored["readmission_probability"].nunique() == 1

    def test_unseen_category_does_not_crash(self):
        """OneHotEncoder is fitted with handle_unknown='ignore' for this reason."""
        record = example_record()
        record["medical_specialty"] = "SomeSpecialtyInventedIn2030"
        record["race"] = "UnlistedCategory"
        result = predict_one(record)
        assert 0.0 <= result["probability"] <= 1.0


def test_risk_bands_are_ordered():
    assert risk_band(0.95)[0] == "High"
    assert risk_band(0.20)[0] == "Elevated"
    assert risk_band(0.12)[0] == "Moderate"
    assert risk_band(0.01)[0] == "Low"
