"""Reload the persisted model from disk and re-score the held-out test split.

This is deliberately separate from ``train.py``. It imports nothing from the
training run beyond the saved ``.joblib`` file, so if it reproduces the test
metrics then the artefact really is self-contained and the Streamlit app will
behave exactly as the reported numbers claim.
"""

from __future__ import annotations

import json
import sys

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from config import METRICS_PATH, RANDOM_STATE
from predict import load_artifact
from preprocess import make_splits, prepare

TOLERANCE = 1e-6


def main() -> int:
    print("Reloading artefact and reconstructing the held-out split...\n")
    artifact = load_artifact()
    pipeline, threshold = artifact["pipeline"], artifact["threshold"]

    X, y, patient_groups = prepare()
    splits = make_splits(X, y, patient_groups, RANDOM_STATE)
    X_test, y_test, groups_test = splits["test"]
    _, _, groups_train = splits["train"]

    assert not set(groups_train) & set(groups_test), "patient leakage detected"

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    pr_auc = average_precision_score(y_test, probabilities)
    roc_auc = roc_auc_score(y_test, probabilities)

    print(f"Model:        {artifact['model_name']}")
    print(f"Test rows:    {len(X_test):,}  ({len(set(groups_test)):,} unique patients)")
    print(f"Threshold:    {threshold:.4f}\n")
    print(f"PR-AUC:       {pr_auc:.4f}   (no-skill baseline {y_test.mean():.4f})")
    print(f"ROC-AUC:      {roc_auc:.4f}")
    print(f"Lift over no-skill: {pr_auc / y_test.mean():.2f}x\n")
    print(classification_report(y_test, predictions,
                                target_names=["No readmission", "Readmitted <30d"],
                                digits=3, zero_division=0))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, predictions))

    if not METRICS_PATH.exists():
        print("\nNo metrics.json to compare against — run train.py first.")
        return 0

    recorded = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["test"]
    drift_pr = abs(recorded["pr_auc"] - pr_auc)
    drift_roc = abs(recorded["roc_auc"] - roc_auc)
    print(f"\nAgainst metrics.json:  PR-AUC drift {drift_pr:.2e}   ROC-AUC drift {drift_roc:.2e}")

    if drift_pr > TOLERANCE or drift_roc > TOLERANCE:
        print("MISMATCH — the saved artefact does not reproduce the recorded metrics.")
        return 1

    print("Reproduced the recorded test metrics exactly. Artefact is self-contained.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
