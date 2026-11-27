# Member 4 final report — Shadhir

Finalized 2026-11-19 (Asia/Colombo). Project: Smart Blood Glucose Prediction Using Machine Learning.

## Objective and team scope

Predict target_glucose_30min, the glucose value at the exact timestamp 30 minutes after prediction time. ShanghaiT2DM and CGMacros are analyzed separately. Member 1 completed preprocessing and feature engineering. Member 2 compared persistence, Ridge, KNN, SVR, Random Forest and Gradient Boosting and saved the trained pipelines. Member 3 completed development-only Ridge feature-group comparisons and handoff audits. Member 4 adds explainability and participant-pattern clustering without replacing those validated results.

| Dataset | Reported ML-ready rows | Total participants | Approved inputs | Development / locked test | Development rows | Clustering eligible |
|---|---:|---:|---:|---|---:|---:|
| shanghai | 111,753 | 100 | 25 | 80 / 20 | 91,829 | 80 |
| cgmacros | 678,070 | 45 | 39 | 36 / 9 | 534,235 | 35 |

Full-cohort counts above are inventory metadata from Member 1’s saved audit; Member 4 analyzed development measurements only. See member4_numerical_claims.csv for scalar result provenance, the phase tables linked below, and member4_final_verification.json for final checks.

## Member 4 safeguards and inherited model findings

The existing participant splits and five development folds are reused. Final-test measurements, targets, predictions and cluster assignments are excluded. Predictive preprocessing is fitted only on training participants inside the relevant pipeline. Saved all-development models are used only for explicitly descriptive coefficients/tree importance; held-out Ridge explanations use cached training-fold clones. IDs, timestamps and target are excluded from predictive X. Participant clustering excludes target, predictions, errors, clinical variables and IDs as predictors.

Member 3 completed five Shanghai feature configurations and six CGMacros configurations across five folds, giving 25 and 30 experiments. Ridge was Member 2’s best mean-validation-MAE model on both datasets. These are development results, not final-test estimates.

| Dataset, all-feature Ridge | MAE | RMSE | R² |
|---|---:|---:|---:|
| shanghai | 9.5422 | 13.4743 | 0.9218 |
| cgmacros | 8.2331 | 11.8964 | 0.9009 |

Shanghai glucose + meal had observed mean MAE 9.5405, about 0.001756 below all features. No statistical superiority is established; Member 4 retains all approved features for primary explanations. CGMacros SVR used a participant-balanced training subset, so it has a resource/protocol difference from other models.

## Ridge coefficients and stability

Two saved development-fitted Ridge models and ten training-fold clones are kept distinct. Transformed names map exactly through fitted preprocessing. Numeric coefficients are reported with original-unit slopes and fixed reference-SD rescaling for fold comparisons. Shanghai sex uses full Female/Male one-hot coding, with no dropped reference; category contrasts are reported separately. CGMacros sex remains the approved numeric code. Numeric magnitudes and dummy offsets are not mixed into one comparable coefficient ranking.

shanghai: 23/24 numeric signs are unchanged across all five training fits. Largest saved absolute numeric coefficients (signed, per reference SD): glucose_lag_45min -48.2505; glucose_lag_30min +26.7316; rolling_glucose_max_60min +22.5866.

cgmacros: 32/39 numeric signs are unchanged across all five training fits. Largest saved absolute numeric coefficients (signed, per reference SD): rolling_glucose_mean_60min -457.2444; glucose_lag_30min +126.6988; current_glucose +114.5472.

All 12 pipelines passed numerical prediction reconstruction; the maximum original-scale residual is 9.66e-13. Correlated current glucose, lags, changes, slopes and rolling summaries can share or offset weights. A negative lag or large rolling-mean coefficient is not a protective/risk factor or causal effect. Fold dispersion is descriptive, not a confidence interval. [Detailed Ridge report](ridge_coefficient_interpretation.md).

## Permutation importance and temporal sensitivity

MAE degradation is permuted MAE minus original sample MAE; positive means worse predictions. All 7,300 fold/repeat scores are retained, including 1,088 negatives. Individual and approved-group permutations use one shared donor-row mapping within each group. Ten repeats use seed 42, with deterministic equal participant sampling from complete observed blocks. Shanghai samples 240 rows per held-out participant and CGMacros 480. Every development participant is covered across the five held-out folds.

| Dataset | Glucose-history global-row MAE loss | Within-participant block MAE loss |
|---|---:|---:|
| shanghai | 42.4255 | 31.8274 |
| cgmacros | 27.9895 | 13.8985 |

Ordinary row shuffling breaks time order and can create implausible correlated input combinations; large individual losses may be off-distribution stress. Within-participant block shuffling preserves local block order but not long trajectories, clock alignment or dependencies with unpermuted columns. Constant clinical features cannot be identified by within-person perturbations. Shanghai has some within-person clinical value/missingness variation, so clinical block importance is not uniformly exactly zero. Fold means are equally weighted; repeats and rows are not independent participants. [Permutation report](permutation_importance_report.md).

## Tree importance and SHAP

Four original Random Forest/Gradient Boosting hashes match the supplied inventory. Fitted transformed impurity importance is mapped to original inputs, summing expanded dummy columns. These are descriptions of development-fitted trees, not held-out tree scores. Impurity importance can favor high-cardinality/continuous inputs, and correlated variables can share or monopolize split credit.

shanghai: random_forest: current_glucose, normalized importance 0.9030; gradient_boosting: current_glucose, normalized importance 0.9379.

cgmacros: random_forest: current_glucose, normalized importance 0.9109; gradient_boosting: current_glucose, normalized importance 0.8940.

SHAP 0.52.0 LinearExplainer uses an Independent masker and identity output in the fitted transformed space. Backgrounds contain eight rows per training participant and explanations 24 rows per held-out participant; the masker retains the full balanced background. A bounded pilot passed before scaling to all folds. All 2,784 explanations passed additivity with maximum residual 7.96e-13 (atol=1e-7, rtol=1e-9).

shanghai: largest aggregate mean |SHAP| is glucose_lag_45min (36.6000 mg/dL).

cgmacros: largest aggregate mean |SHAP| is rolling_glucose_mean_60min (308.5342 mg/dL).

Independent masking breaks feature dependence and does not provide conditional/causal attribution. Signed dummy/group contributions are summed per row before absolute aggregation. Mean absolute summaries average within participants, then within folds, then equally across folds; a participant-weighted alternative is also saved. Six local examples were chosen by a fixed ID/timestamp rule before looking at SHAP and remain private. Cross-method ranks differ because model, background, scale and perturbation questions differ; their raw numeric magnitudes are not interchangeable. [Tree/SHAP report](tree_shap_interpretation.md).

## Participant features, eligibility and clustering

Participant construction uses current glucose and recorded time only for the primary summaries. Eligibility and missingness rules were saved before computation: sufficient observed-slot coverage, valid gap-free change pairs and paired day/night dates; no interpolation or primary feature imputation. The original four candidate dimensions represent level, SD, absolute 15-minute change and day/night contrast. CV/IQR remain alternatives. A separately disclosed post-construction/pre-clustering redundancy refinement omits SD-correlated change from CGMacros primary features. Clinical summaries are separate post-selection descriptions.

Shanghai retains all development participants and four features. CGMacros retains 35 and three features; one participant is excluded for low observed-slot coverage, insufficient gap-free pairs and insufficient paired dates. Its long recording span is not treated as continuous coverage. Measured isolated meal-response summaries qualify as secondary-only sets, not primary inputs. [Feature and exclusion report](participant_summary_audit.md).

K-Means and Euclidean Ward were compared at k=2–6, separately per dataset, in the full selected standardized participant space. StandardScaler is fit only on the eligible development table; no imputation. K-Means uses seed 42 and n_init=50. All candidate scores/configurations are saved. Small clusters are flagged below four Shanghai or three CGMacros participants. Silhouette, DBI, sizes and supplementary K-Means inertia inform the shortlist; no metric alone establishes a solution. [Candidate report](clustering_preliminary_selection.md).

Stability includes single-/multi-start K-Means seeds, repeated 80% participant subsampling, existing fold omissions, alternate features/scaling, strict coverage and complete-day equal-weight profiles. Scalers are refitted inside each subset; label comparisons use shared IDs only. Agglomerative is refitted rather than asked to predict unseen participants. Frozen exploratory heuristics plus multimetric ranks and readable profiles select K-Means k=2 for both datasets; k=3 remains a plausible competing solution.

| Dataset | Cluster sizes | Silhouette | DBI | Subsample median / p10 ARI | Feature median ARI | Coverage median ARI |
|---|---|---:|---:|---:|---:|---:|
| shanghai | 33, 47 | 0.3679 | 1.0559 | 1.0000 / 0.9375 | 0.6764 | 0.9750 |
| cgmacros | 25, 10 | 0.5304 | 0.7641 | 1.0000 / 0.8521 | 0.7756 | 0.9408 |

All 1,196 reference and 792 consecutive-subsample shared-ID ARIs were checked. Ward was less stable under participant subsampling. These overlapping perturbation distributions are not confidence intervals, and stability does not prove discrete biological types. Feature-representation sensitivity remains material, especially for Shanghai. [Stability selection report](clustering_stability_selection.md).

## Profiles and figures

shanghai: lower-/higher-average pattern means are 122.35 / 163.06 mg/dL. Two display-only PCs retain 83.1% of selected standardized feature variance. Clustering used the full selected feature space, not the PCA plot.

cgmacros: lower-/higher-average pattern means are 93.18 / 142.01 mg/dL. Two display-only PCs retain 94.8% of selected standardized feature variance. Clustering used the full selected feature space, not the PCA plot.

The higher-average pattern also has greater observed variability and larger daytime-minus-nighttime differences. Names are relative descriptors, not diagnoses. Figures cover score curves, sizes, PCA, standardized heatmaps and original-unit distributions. Ten figures are saved in PNG and SVG. Identifiers are not annotated; exact coordinates/clinical joins are private. Clinical differences were described only after assignments were fixed, with feature-specific consistent-value denominators, small-cell suppression and no significance/causal claims. [Visual interpretation](clustering_visual_interpretation.md).

## Limitations and unresolved provenance

The original modeling notebook differs from Asly’s manifest: expected a59ec8764b87801f581ee65f93964eead1c1d49374d6fb1161fb7aef77c1ea42; supplied 7f3c5cf3a95249d4f487b643055f41a65f02f7391b545a7928dce2a1196768e4. The ZIP copy matched the supplied notebook at readiness auditing. The cause remains unresolved. Original model hashes independently match; no old manifest was repaired. This qualification remains even though Member 4 deliverables are complete.

Imported Member 1 dictionaries/code at commit 7e75bda108b3abf6f6401bd7620cec9d00eda4ab support mg/dL for glucose and target, and mg/dL/min for slope. Matching schemas and development-only formula/target checks support this lineage, but raw preprocessing was not reproduced. Earlier figures labeled units unverified are preserved as historical outputs; future interpretation uses the reconciliation addendum. [Metadata reconciliation](metadata_reconciliation.md).

Recordings are forecasting-eligible subsets, not complete sensor wear-time. Gaps, recording duration, missingness, unmarked Shanghai session boundaries, recorded-clock timezone uncertainty and meal-recording reliability can affect summaries. Datasets are not pooled. Time-series rows, folds, repeats and overlapping subsamples are dependent. Small participant cohorts, representation choices and clinical confounding limit generalization. No clinical validation or final-test performance is claimed.

The supplied virtual environment references a missing interpreter. Working Python differs from the original modeling Python, and the timezone package differs from Member 1 requirements. Current versions and installation/reproduction limitations are explicitly recorded; no dependency was installed or upgraded for finalization.

## Completion and validation

All 36 focused synthetic/leakage/mapping tests passed. All 252 protected original files retain baseline hashes. Member 3’s report/model manifests pass, all phase manifests match, and participant/exclusion/selected-assignment checks pass. The disclosed notebook discrepancy is the sole expected Member 2 manifest mismatch. member4_integrity_manifest.csv covers the final publishable package; private local artifacts have a separate ignored manifest.

- [x] Development-only readiness/data audits and metadata reconciliation.
- [x] Ridge coefficients, fold stability, individual/group/block permutation importance.
- [x] Tree importance and held-out Ridge SHAP with mapping/additivity checks.
- [x] Participant features, exclusions, candidate comparison and perturbation stability.
- [x] Fixed descriptive configurations, profiles and visualization package.
- [x] Final report, reproducibility guide, handoff, numerical provenance and integrity manifest.
- [ ] Final-test evaluation — deliberately outside Member 4 scope.
- [ ] Git publication/review of remaining local work — separate action, not performed by this finalization.

## Brief presentation / viva summary

1. We predict glucose exactly 30 minutes ahead; teammates completed preprocessing and classical model comparison.
2. I kept final-test participants locked and reused participant-wise development folds.
3. Ridge explanations depend strongly on correlated glucose histories; coefficients and SHAP are not medical causation.
4. Group permutation and temporal sensitivity show why single-feature shuffling can exaggerate reliance on redundant inputs.
5. Participant summaries support a development-only two-pattern K-Means description in each dataset, with explicit coverage exclusions.
6. The chosen partition is stable to many participant omissions, but feature choices and small cohorts limit claims of distinct biological types.
7. All artifacts are traceable; final testing belongs to the team’s separate locked protocol.

Member 4 development-only analysis: COMPLETE.
Final-test evaluation: NOT STARTED.
