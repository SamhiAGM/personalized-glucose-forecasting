# personalized-glucose-forecasting
Classical machine learning for 30-minute glucose forecasting, model explanations and exploratory participant-pattern clustering using ShanghaiT2DM and CGMacros.
## Data Preprocessing and Feature Engineering

The preprocessing and feature-engineering pipeline prepares the ShanghaiT2DM and CGMacros datasets for 30-minute blood glucose forecasting.

### ShanghaiT2DM

- 100 participants
- 111,753 final ML-ready observations
- 25 approved model features
- Prediction target: glucose at t + 30 minutes
- Duplicate participant/timestamps: 0
- Missing prediction targets: 0
- Incorrect target horizons: 0
- Final audit status: PASS

### CGMacros

- 45 participants
- 678,070 final ML-ready observations
- 39 approved model features
- Prediction target: glucose at t + 30 minutes
- Duplicate participant/timestamps: 0
- Missing prediction targets: 0
- Incorrect target horizons: 0
- Final audit status: PASS

### Feature Groups

The preprocessing pipeline creates features from:

- Recent glucose history
- Time and temporal information
- Meal and nutrition information
- Participant and clinical characteristics
- Activity and heart-rate information where supported

### Final Generated Datasets

The pipeline generates:

- `data/processed/shanghai_ml_ready.csv`
- `data/processed/cgmacros_ml_ready.csv`

Raw and generated datasets are excluded from Git and must be stored or generated locally.

### Important Modeling Rules

- Split train, validation, and test data by participant ID rather than randomly splitting rows.
- Fit missing-value imputation using training participants only.
- Fit scaling using training participants only.
- `participant_id`, `timestamp`, and `target_timestamp_30min` are metadata and should not be model inputs.
- `target_glucose_30min` is the regression target and must never be included in the input feature matrix.
- ShanghaiT2DM and CGMacros should not be directly concatenated until their feature definitions and units are harmonized.
## Member 4 — Explainability and participant clustering

Member 4’s development-only work is complete for both datasets. It includes leakage/data audits, Ridge coefficient stability, held-out individual/group permutation importance with block sensitivity, descriptive tree importance, held-out Ridge SHAP, coverage-aware participant features, clustering comparison/stability and final visualizations. Executable scripts are in `notebooks/member4/`; placeholder notebooks are not the reproduction entry point.

| Dataset | Development / locked-test participants | Clustering eligible | Selected descriptive configuration |
|---|---|---:|---|
| ShanghaiT2DM | 80 / 20 | 80 | K-Means k=2, four participant features |
| CGMacros | 36 / 9 | 35 | K-Means k=2, three participant features |

See [final report](reports/member4/member4_final_report.md), [reproducibility guide](reports/member4/member4_reproducibility.md), [handoff](reports/member4/member4_to_team_handoff.md) and [integrity manifest](reports/member4/member4_integrity_manifest.csv). The Member 4 dependency pins are separate from the original preprocessing requirements: `notebooks/member4/requirements-member4.txt`.

Source-root paths are configurable for analysis scripts. Approved source datasets/original models are external, read-only inputs; fitted caches, participant-linked `*.local.csv` files and row-level SHAP outputs remain local and ignored. Full verification needs those authorized local artifacts. Public aggregate outputs cannot substitute for private sampling/assignment evidence.

Predictive preprocessing remains training-participant-only. Full-development descriptive clustering uses preprocessing fitted on eligible development participants; subset stability refits preprocessing within each subset. PCA is display-only. Model explanations are not medical causation; participant patterns are not diagnoses. The final report documents remaining notebook-provenance, environment and sampling/representation limitations.

Member 4 development-only analysis: COMPLETE.
Final-test evaluation: NOT STARTED.
