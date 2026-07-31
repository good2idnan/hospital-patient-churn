# Hospital Patient Churn Prediction

Predicting **unplanned readmission within 30 days of discharge** — the patient a hospital failed to keep well — from 99,340 diabetic inpatient encounters across 130 US hospitals.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-006ACC)
![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Why this problem

Early readmission carries a clinical cost and, under programmes such as the US Hospital Readmissions Reduction Program, a direct financial penalty. Hospitals run transitional-care programmes to prevent it, but those programmes have limited capacity — so the practical question is not "who will be readmitted" but **"which patients should get the limited follow-up slots"**. That makes this a ranking problem evaluated under class imbalance, not an accuracy problem.

## Results

Measured on a **14,859-encounter test split scored exactly once**.

| Metric | Value | Note |
|---|---|---|
| **PR-AUC** | **0.232** | Headline metric. No-skill baseline is 0.113 → **2.05× lift** |
| ROC-AUC | 0.677 | |
| Recall | 28.5% | at the F1-optimal threshold of 0.621 |
| Precision | 25.0% | |
| F1 | 0.266 | |
| Brier score | 0.209 | calibration error |

**PR-AUC is the headline, not ROC-AUC.** Only 11.3% of encounters end in a 30-day readmission, and on a problem that imbalanced ROC-AUC flatters a model that is not useful at any real operating point.

### Deployment operating point

A screening programme is budgeted by follow-up capacity, so recall is fixed first and precision is whatever it turns out to be:

| Target recall | Threshold | Achieved recall | Precision |
|---|---|---|---|
| 60% | 0.541 | 60.0% | 25.9% |

Catching 60% of readmissions means enrolling roughly **3.9 patients per genuine case**. That is the number a care-management lead actually needs.

### Model comparison (validation PR-AUC)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| **XGBoost** | **0.217** | 0.663 |
| LightGBM | 0.216 | 0.660 |
| XGBoost + SMOTE | 0.215 | 0.664 |
| Random Forest | 0.213 | 0.667 |
| Logistic Regression | 0.208 | 0.660 |

SMOTE did not beat plain `scale_pos_weight`, which is worth knowing before reaching for it by reflex.

![ROC and precision-recall curves](reports/figures/roc_pr_curves.png)

---

## Two corrections most public notebooks skip

This dataset is widely used, and reported scores on it are often far higher than what is genuinely achievable. Two data issues explain most of that gap.

### 1. Patients who cannot be readmitted

Discharge dispositions `11, 13, 14, 19, 20, 21` mean the patient **died or entered hospice**. They cannot be readmitted, so labelling them "no readmission" teaches the model that a structurally impossible outcome is a negative case.

→ **2,423 encounters removed.**

### 2. The same patient in both train and test

A single `patient_nbr` spans up to 40 encounters. Splitting on rows puts the same person on both sides, and the model recognises the patient instead of generalising.

→ Splitting uses **`GroupShuffleSplit` on `patient_nbr`**, and training **asserts zero overlap** across all three splits before proceeding:

```python
assert not train_patients & test_patients, "patient leakage: train and test overlap"
```

Measured effect: deduplicating naively to one encounter per patient drops the positive rate from 11.4% to 9.0% and costs 0.03 ROC-AUC plus 42% of the rows. Grouping instead of dropping keeps the prior-admission history — which carries most of the signal — while still guaranteeing no patient spans a split.

---

## Method

**Cohort** — 101,766 raw encounters → 99,340 modelled (69,987 unique patients), 35 features.

**Cleaning and feature engineering**
- Dropped `weight` (~97% missing) and the constant columns `examide` / `citoglipton`.
- ICD-9 `diag_1/2/3` mapped to nine clinical chapters (Circulatory, Respiratory, Diabetes, …) per the Strack et al. (2014) convention.
- Age bands ordinal-encoded; admission type, discharge disposition and admission source collapsed from raw numeric IDs into meaningful groups.
- Engineered: `total_prior_visits`, `service_utilization`, `n_meds_active`, `n_med_changes`.
- Missing-value tokens normalised across both sources (UCI writes `NaN`, the Kaggle mirror writes `?`).

**Modelling** — 70/15/15 group split. Logistic Regression, Random Forest, XGBoost and LightGBM, each told about the imbalance in its own idiom (`class_weight` / `scale_pos_weight`), benchmarked against SMOTE. Selection on validation PR-AUC; the winner is refitted on train+validation before the single test scoring.

**Top drivers** (mean |SHAP|): `number_inpatient`, `discharge_group_Transferred`, `discharge_group_Home`, `total_prior_visits`, `number_diagnoses`.

![SHAP summary](reports/figures/shap_summary.png)

---

## The app

```bash
streamlit run app.py
```

Four pages:

- **Discharge risk** — score one encounter at discharge, with a SHAP decomposition of that specific prediction and a prior-utilisation panel.
- **Cohort scoring** — upload a discharge list, get it back ranked by risk with a downloadable CSV. The top of the table *is* the intervention list.
- **Model performance** — every number on this page is read from `reports/metrics.json`, not hard-coded.
- **About** — methodology and limitations.

---

## Quickstart

```bash
git clone <this-repo>
cd hospital-patient-churn
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
python src/download_data.py    # ~19 MB, no API key needed
python src/train.py            # ~45 s
python src/evaluate.py
pytest tests/ -q
streamlit run app.py
```

**No Kaggle credentials required.** The data is fetched from the UCI ML Repository, which serves it unauthenticated; a Kaggle public mirror is the automatic fallback. `download_data.py` asserts the shape is exactly 101,766 × 50 before writing anything.

---

## Project structure

```
hospital-patient-churn/
├── app.py                    # Streamlit entry point (st.navigation)
├── app_pages/                # assess · batch · performance · about
├── src/
│   ├── config.py             # paths, constants, feature lists
│   ├── download_data.py      # fetch + shape verification
│   ├── preprocess.py         # cohort rules, ICD-9 grouping, features, splits
│   ├── train.py              # model comparison, figures, metrics.json
│   ├── evaluate.py           # reload artefact, reproduce test metrics
│   ├── predict.py            # shared inference entry point
│   └── ui.py                 # Streamlit helpers
├── models/                   # churn_pipeline.joblib + feature_schema.json
├── reports/                  # metrics.json + figures/
└── tests/test_pipeline.py    # 11 tests incl. leakage guards
```

The trained artefact is a **single `sklearn.Pipeline`** (preprocessing + estimator). `predict.py` is the only inference path, so the app can never drift out of sync with how the model was fitted.

---

## Verification

`evaluate.py` imports nothing from the training run except the saved `.joblib`. It rebuilds the split, re-scores, and compares against the recorded metrics:

```
PR-AUC:       0.2321   (no-skill baseline 0.1131)
ROC-AUC:      0.6770
Lift over no-skill: 2.05x
Against metrics.json:  PR-AUC drift 0.00e+00   ROC-AUC drift 0.00e+00
Reproduced the recorded test metrics exactly. Artefact is self-contained.
```

`pytest` covers ICD-9 grouping, null-freeness, split determinism, batch/single consistency, unseen-category handling, and the leakage guard.

---

## Limitations

- **Every patient is diabetic.** This is a diabetes-related admissions cohort; it does not generalise to a general medical population.
- **Data is from 1999–2008.** Care pathways, readmission policy and coding practice have all moved since.
- **Only in-network readmissions are visible.** A patient readmitted elsewhere appears as a negative case, so the true positive rate is higher than 11.3%.
- **Precision is low by construction.** Most flagged patients will not be readmitted. The model allocates scarce follow-up capacity; it does not make decisions about individuals.
- **ROC-AUC of 0.68 is the realistic ceiling** for this data, consistent with the published literature (typically 0.63–0.70). Readmission depends heavily on housing, social support, medication adherence and follow-up access — none of which appear in an administrative record. A calibrated 0.68 that is honest about its limits is more useful than a 0.95 produced by leaking patients across the split.
- **Not validated for clinical use.** This is a demonstration of method, not a medical device.

## Data and licence

Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*, BioMed Research International. Dataset: [UCI ML Repository #296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (CC BY 4.0).

Code released under the MIT Licence.
