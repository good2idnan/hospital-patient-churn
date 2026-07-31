"""Train, compare and persist the 30-day readmission model.

Model selection is driven by average precision (PR-AUC) on a held-out
validation split. With a ~9% positive rate, ROC-AUC is a flattering metric —
a model can look respectable there while being useless at the operating point
a care-management team would actually run it at.

The test split is scored exactly once, at the very end.
"""

from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_FEATURES,
    FIGURES,
    METRICS_PATH,
    MODEL_PATH,
    MODELS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)
from preprocess import make_splits, prepare

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ACCENT = "#2563eb"
ACCENT_ALT = "#dc2626"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                  min_frequency=20), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def candidate_models(scale_pos_weight: float) -> dict:
    """Four families, each told about the class imbalance in its own idiom."""
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", C=0.1,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=20,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            subsample=0.85, colsample_bytree=0.85, min_child_weight=5,
            reg_lambda=2.0, scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr", tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=31,
            min_child_samples=40, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.85, reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight, verbose=-1,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def score(y_true, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "threshold": float(threshold),
    }


def best_f1_threshold(y_true, probabilities) -> float:
    """Pick the operating point on the validation split, never on test."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def threshold_for_recall(y_true, probabilities, target_recall: float = 0.60) -> dict:
    """The operating point a care team would actually deploy at.

    Screening programmes are budgeted by how many patients they can follow up,
    so recall is fixed first and the resulting precision is what it is.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    viable = np.where(recall[:-1] >= target_recall)[0]
    if len(viable) == 0:
        return {}
    index = viable[np.argmax(precision[:-1][viable])]
    return {
        "target_recall": target_recall,
        "threshold": float(thresholds[index]),
        "precision": float(precision[index]),
        "recall": float(recall[index]),
    }


def plot_model_comparison(results: dict, positive_rate: float) -> None:
    names = list(results)
    pr_scores = [results[n]["pr_auc"] for n in names]
    roc_scores = [results[n]["roc_auc"] for n in names]

    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(8, 4.2))
    axis.barh(positions + 0.2, pr_scores, height=0.38, color=ACCENT, label="PR-AUC")
    axis.barh(positions - 0.2, roc_scores, height=0.38, color="#94a3b8", label="ROC-AUC")
    axis.axvline(positive_rate, color=ACCENT_ALT, linestyle="--", linewidth=1.2,
                 label=f"No-skill PR-AUC ({positive_rate:.3f})")
    axis.set_yticks(positions, names)
    axis.set_xlabel("Score (validation split)")
    axis.set_title("Model comparison — 30-day readmission")
    axis.legend(loc="lower right", frameon=False, fontsize=8)
    for position, value in zip(positions, pr_scores):
        axis.text(value + 0.005, position + 0.2, f"{value:.3f}", va="center", fontsize=8)
    figure.savefig(FIGURES / "model_comparison.png")
    plt.close(figure)


def plot_curves(y_test, probabilities, positive_rate: float) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    axes[0].plot(fpr, tpr, color=ACCENT, lw=2,
                 label=f"ROC-AUC = {roc_auc_score(y_test, probabilities):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#cbd5e1", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="ROC curve (test)")
    axes[0].legend(frameon=False)

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    axes[1].plot(recall, precision, color=ACCENT, lw=2,
                 label=f"PR-AUC = {average_precision_score(y_test, probabilities):.3f}")
    axes[1].axhline(positive_rate, ls="--", color=ACCENT_ALT, lw=1.2,
                    label=f"No skill = {positive_rate:.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (test)")
    axes[1].legend(frameon=False)

    figure.savefig(FIGURES / "roc_pr_curves.png")
    plt.close(figure)


def plot_confusion(y_test, predictions) -> None:
    matrix = confusion_matrix(y_test, predictions)
    figure, axis = plt.subplots(figsize=(4.6, 4))
    axis.imshow(matrix, cmap="Blues")
    axis.grid(False)
    labels = ["Not readmitted", "Readmitted <30d"]
    axis.set_xticks([0, 1], labels, fontsize=9)
    axis.set_yticks([0, 1], labels, rotation=90, va="center", fontsize=9)
    axis.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix (test)")
    peak = matrix.max()
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center",
                      color="white" if matrix[row, column] > peak / 2 else "#1e293b",
                      fontsize=12, fontweight="bold")
    figure.savefig(FIGURES / "confusion_matrix.png")
    plt.close(figure)


def plot_calibration(y_test, probabilities) -> None:
    fraction, mean_predicted = calibration_curve(y_test, probabilities, n_bins=10, strategy="quantile")
    figure, axis = plt.subplots(figsize=(5, 4.2))
    axis.plot([0, 1], [0, 1], "--", color="#cbd5e1", lw=1, label="Perfectly calibrated")
    axis.plot(mean_predicted, fraction, "o-", color=ACCENT, lw=2, label="Model")
    axis.set(xlabel="Mean predicted risk", ylabel="Observed readmission rate",
             title=f"Calibration (Brier = {brier_score_loss(y_test, probabilities):.4f})")
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "calibration_curve.png")
    plt.close(figure)


def plot_shap(pipeline, X_sample: pd.DataFrame, model_name: str) -> list | None:
    """Tree SHAP on the fitted estimator, in transformed feature space."""
    if model_name not in {"XGBoost", "LightGBM", "Random Forest"}:
        return None
    try:
        import shap
    except ImportError:
        return None

    transformed = pipeline.named_steps["preprocessor"].transform(X_sample)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    frame = pd.DataFrame(transformed, columns=names)

    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    values = explainer.shap_values(frame)
    if isinstance(values, list):
        values = values[1]
    if values.ndim == 3:
        values = values[:, :, 1]

    shap.summary_plot(values, frame, max_display=18, show=False, plot_size=(9, 6))
    plt.title(f"SHAP feature impact — {model_name}", fontsize=11)
    plt.savefig(FIGURES / "shap_summary.png", bbox_inches="tight")
    plt.close("all")

    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1][:20]
    return [{"feature": str(names[i]), "mean_abs_shap": float(importance[i])} for i in order]


def main() -> int:
    started = time.time()
    print("=" * 74)
    print("HOSPITAL PATIENT CHURN — 30-DAY READMISSION MODEL")
    print("=" * 74)

    print("\n[1/6] Preparing cohort")
    X, y, patient_groups = prepare(save_schema=True)

    # 70 / 15 / 15 split on patient_nbr, not on rows. A patient with twenty
    # encounters lands entirely in one split, so the model is always scored on
    # people it has never seen — while still learning from their full history.
    splits = make_splits(X, y, patient_groups, RANDOM_STATE)
    X_train, y_train, groups_train = splits["train"]
    X_val, y_val, groups_val = splits["val"]
    X_test, y_test, groups_test = splits["test"]

    # Fail loudly rather than quietly reporting an inflated score.
    train_patients, val_patients, test_patients = (
        set(groups_train), set(groups_val), set(groups_test))
    assert not train_patients & test_patients, "patient leakage: train and test overlap"
    assert not train_patients & val_patients, "patient leakage: train and val overlap"
    assert not val_patients & test_patients, "patient leakage: val and test overlap"

    print(f"  train {X_train.shape}   val {X_val.shape}   test {X_test.shape}")
    print(f"  patients: {len(train_patients):,} train / {len(val_patients):,} val "
          f"/ {len(test_patients):,} test — zero overlap verified")

    positive_rate = float(y_train.mean())
    scale_pos_weight = (1 - positive_rate) / positive_rate
    print(f"  positive rate {positive_rate:.4%}   scale_pos_weight {scale_pos_weight:.2f}")

    print("\n[2/6] Training candidates")
    validation_results, fitted = {}, {}
    for name, estimator in candidate_models(scale_pos_weight).items():
        clock = time.time()
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_val)[:, 1]
        threshold = best_f1_threshold(y_val, probabilities)
        validation_results[name] = score(y_val, probabilities, threshold)
        fitted[name] = pipeline
        print(f"  {name:<20} PR-AUC {validation_results[name]['pr_auc']:.4f}"
              f"   ROC-AUC {validation_results[name]['roc_auc']:.4f}"
              f"   ({time.time() - clock:.1f}s)")

    print("\n[3/6] Checking SMOTE against class weighting")
    smote_result = None
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        from xgboost import XGBClassifier

        smote_pipeline = ImbPipeline([
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ("model", XGBClassifier(
                n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.85,
                colsample_bytree=0.85, min_child_weight=5, reg_lambda=2.0,
                eval_metric="aucpr", tree_method="hist",
                random_state=RANDOM_STATE, n_jobs=-1)),
        ])
        smote_pipeline.fit(X_train, y_train)
        smote_probabilities = smote_pipeline.predict_proba(X_val)[:, 1]
        smote_result = score(y_val, smote_probabilities,
                             best_f1_threshold(y_val, smote_probabilities))
        print(f"  XGBoost + SMOTE      PR-AUC {smote_result['pr_auc']:.4f}"
              f"   ROC-AUC {smote_result['roc_auc']:.4f}")
        validation_results["XGBoost + SMOTE"] = smote_result
        fitted["XGBoost + SMOTE"] = smote_pipeline
    except Exception as error:  # noqa: BLE001
        print(f"  skipped: {error}")

    best_name = max(validation_results, key=lambda n: validation_results[n]["pr_auc"])
    best_pipeline = fitted[best_name]
    print(f"\n[4/6] Winner on validation PR-AUC: {best_name}")

    plot_model_comparison(validation_results, positive_rate)

    # Refit the winner on train + validation so the shipped model sees 85% of
    # the data, then score the untouched test split once.
    print("\n[5/6] Refitting winner on train+val, scoring test once")
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])
    best_pipeline.fit(X_full, y_full)

    validation_probabilities = best_pipeline.predict_proba(X_val)[:, 1]
    operating_threshold = best_f1_threshold(y_val, validation_probabilities)

    test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = score(y_test, test_probabilities, operating_threshold)
    recall_operating_point = threshold_for_recall(y_val, validation_probabilities, 0.60)

    print(f"  TEST  PR-AUC {test_metrics['pr_auc']:.4f}   ROC-AUC {test_metrics['roc_auc']:.4f}"
          f"   F1 {test_metrics['f1']:.4f}   recall {test_metrics['recall']:.4f}")
    print(f"  no-skill PR-AUC baseline = {float(y_test.mean()):.4f}")

    predictions = (test_probabilities >= operating_threshold).astype(int)
    print("\n" + classification_report(y_test, predictions,
                                       target_names=["No readmission", "Readmitted <30d"],
                                       digits=3, zero_division=0))

    plot_curves(y_test, test_probabilities, float(y_test.mean()))
    plot_confusion(y_test, predictions)
    plot_calibration(y_test, test_probabilities)
    top_features = plot_shap(best_pipeline, X_test.sample(min(2000, len(X_test)),
                                                          random_state=RANDOM_STATE), best_name)

    print("\n[6/6] Saving artefacts")
    joblib.dump({
        "pipeline": best_pipeline,
        "model_name": best_name,
        "threshold": operating_threshold,
        "features": list(X.columns),
        "trained_rows": int(len(X_full)),
    }, MODEL_PATH, compress=3)

    payload = {
        "project": "Hospital Patient Churn Prediction",
        "task": "Binary classification — unplanned readmission within 30 days",
        "dataset": {
            "source": "UCI ML Repository id 296 (Diabetes 130-US Hospitals, 1999-2008)",
            "raw_rows": 101766,
            "cohort_rows": int(len(X)),
            "features": int(X.shape[1]),
            "positive_rate": round(float(y.mean()), 5),
            "unique_patients": int(patient_groups.nunique()),
            "cohort_rules": [
                "Removed discharge dispositions 11/13/14/19/20/21 (expired or hospice) "
                "— these patients cannot be readmitted, so the label is undefined",
                "Split on patient_nbr with GroupShuffleSplit so no patient appears in "
                "two splits; asserted zero overlap at train time",
            ],
        },
        "split": {
            "train": int(len(X_train)), "validation": int(len(X_val)), "test": int(len(X_test)),
            "strategy": "GroupShuffleSplit on patient_nbr (70/15/15)",
            "patients": {"train": len(train_patients), "validation": len(val_patients),
                         "test": len(test_patients)},
        },
        "best_model": best_name,
        "validation": validation_results,
        "test": test_metrics,
        "test_no_skill_pr_auc": round(float(y_test.mean()), 5),
        "recall_operating_point": recall_operating_point,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "top_features": top_features,
        "runtime_seconds": round(time.time() - started, 1),
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"  model   -> {MODEL_PATH.relative_to(MODELS.parent)}")
    print(f"  metrics -> {METRICS_PATH.name}")
    print(f"  figures -> {len(list(FIGURES.glob('*.png')))} png in reports/figures/")
    print(f"\nDone in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
