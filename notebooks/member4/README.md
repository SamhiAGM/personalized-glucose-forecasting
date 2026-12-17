# Member 4 development data utilities

Run from the repository root with the working system Python 3.13.15. Core dependencies are pandas 3.0.6 and NumPy 2.5.3. The supplied source virtual environment is broken; see the readiness report. No dependencies were changed for this step.

```powershell
python -B notebooks/member4/audit_development_data.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
$env:MEMBER4_SOURCE_ROOT='C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work'
python -B notebooks/member4/test_data_access.py
```

Import from a script in this folder:

```python
from data_access import load_development

data = load_development(source_root, 'shanghai')  # or 'cgmacros'
training, validation = data.fold(1)  # existing fold membership
X_train, y_train = data.xy(training)
X_valid, y_valid = data.xy(validation)
```

The loader preserves approved feature order, string participant IDs and original development file order. It validates metadata and all five folds, fails on unknown source IDs, and filters chunks before returning or analyzing measurement data. It retains missing values and irregular timestamps for explicit downstream decisions. It does not fit imputers/scalers or create new splits. Fit predictive preprocessing only on the returned training subset. Keep participant ID and timestamp metadata available separately for grouped sampling and time-aware audits.

Returned objects are mutable pandas data frames; callers must not append locked rows or alter approved metadata. `xy()` validates participant membership again. The five focused tests cover exact fold membership and X columns, locked-row exclusion across chunk boundaries, duplicate assignments, unknown source IDs, target-column injection, and rejecting a locked participant in an X/y request.

Audit outputs: `results/member4/audit/` and `reports/member4/development_data_audit.md`. Participant-linked coverage files end in `.local.csv` and are ignored by Git. Other files contain aggregate diagnostics. No development records are removed for quality issues in this step. Source files are hashed before and after the audit; all remain unchanged.

The audit records units as unverified rather than inferring them from numeric ranges. Coverage describes ML-ready records, not raw sensor uptime. Do not use recording-span endpoints across large gaps as continuous coverage.

## Ridge coefficient analysis

```powershell
python -B notebooks/member4/test_ridge_coefficients.py
python -B notebooks/member4/ridge_coefficients.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
python -B notebooks/member4/report_ridge_coefficients.py
```

Uses the original saved all-feature Ridge pipelines descriptively, plus training-only clones on the five existing folds per dataset. Hyperparameters and preprocessing are preserved. New fitted caches and hashed provenance sidecars reside in `models/member4/`, which is ignored by Git. The analysis checks source/model/data/split/features/package versions before reusing a cache and refuses incomplete or incompatible caches instead of overwriting them.

Aggregate coefficient tables and correlation diagnostics are in `results/member4/explainability/`; four signed/rank stability figures are in `results/member4/figures/`. The report is `reports/member4/ridge_coefficient_interpretation.md`. The JSON evidence records training scope, cache actions, packages and protected-source integrity. Reference-SD rescaling is a post-fitting reporting step, never a fit/tuning input. Numeric and one-hot categorical magnitudes have separate comparison groups. Final-test rows are excluded before model work.

## Held-out permutation importance

```powershell
python -B notebooks/member4/test_permutation_importance.py
python -B notebooks/member4/permutation_importance.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
# Inspect reports/member4/permutation_pilot.json before scaling up.
python -B notebooks/member4/permutation_importance.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work --run-all
python -B notebooks/member4/verify_permutation_results.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
python -B notebooks/member4/report_permutation_importance.py
```

The first analysis command runs Shanghai Fold 1 as a complete timed pilot. `--run-all` requires the same pilot configuration/script hash, reuses its results, and processes the remaining folds. Existing result files are reused only after identity/hash checks. This analysis never calls `fit()` and verifies the model/split/data hashes against the prior training-fold sidecars.

All approved individual inputs and feature groups are evaluated with 10 repeats of global row permutation and within-participant 60-minute block permutation. The master seed is 42; selected blocks and exact repeat seeds are recorded. Each group shares one donor-row mapping across every column. The response target and participant/timestamp metadata are never permuted as predictors.

Validation samples have equal complete-block row counts per participant within each dataset. The planned maximum is 480 rows; Shanghai is limited to 240 rows by the shortest eligible development recording. CGMacros uses 480 rows. All 80/36 development participants appear once across the held-out folds. Only sampled validation rows are predicted, with the corresponding fold-trained model. No source rows are deleted.

Aggregate results are in `results/member4/permutation/`; exact selected-row/coverage files end in `.local.csv` and remain ignored by Git. Report: `reports/member4/permutation_importance_report.md`. Results use **permuted MAE minus original sample MAE**, retaining all negative values. Fold means are aggregated with equal fold weights; fold SDs are descriptive, and repeat/row counts are not independent participant sample sizes.

Within-participant block permutations cannot identify participant-constant feature reliance. Global permutations can generate implausible combinations of correlated histories and other inputs. Read the report's limitations before interpreting rankings or comparing schemes. Glucose units remain unverified.

The saved-result verifier reads assignment metadata and Member 4 outputs only. It checks exact held-out membership, source-row uniqueness, block continuity, sample/output hashes, seeds, signs, repeat counts and reconstruction of fold/aggregate means. Its record is `reports/member4/permutation_verification.json`.

## Tree importance and SHAP

```powershell
python -B notebooks/member4/test_tree_shap.py
python -B notebooks/member4/tree_shap_analysis.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
# Inspect reports/member4/tree_shap_pilot.json before processing the remaining folds.
python -B notebooks/member4/tree_shap_analysis.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work --all-folds
python -B notebooks/member4/report_tree_shap.py
python -B notebooks/member4/verify_tree_shap.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
```

Tree extraction verifies the original four model hashes and maps fitted transformed outputs to original approved features. It saves normalized impurity importance, with one-hot columns summed, under `results/member4/tree_importance/`. These are descriptions of saved development-fitted trees; no tree refitting or held-out tree-performance claim is made.

Ridge SHAP reuses all ten cached fold models. Training-only backgrounds have eight rows per participant; held-out explanation samples have 24 rows per participant, selected deterministically from the prior permutation samples. SHAP 0.52.0 LinearExplainer with Independent masker uses the full balanced background (explicit max_samples). It checks the exact linear formula and additivity to atol=1e-7, rtol=1e-9. Feature/group contributions sum signed values before taking absolute values.

Tables are in `results/member4/shap/`. Six global plots are in `results/member4/figures/`. The short report is `reports/member4/tree_shap_interpretation.md`; evidence, pilot and verification JSONs record runtime, sampling, hashes, settings and errors. All row-level arrays, sample IDs/indices, private local example manifests and six waterfall PNGs remain in ignored `results/member4/shap/local/`.

The pilot is Shanghai Fold 1. The full run checks its script/configuration identity and reuses that completed fold; the other folds are deterministically recalculated on a rerun. Run the pilot command again before a full rerun if changing the main script. SHAP backgrounds affect the interpretation reference. Independent masking breaks feature dependence and cannot identify causal medical effects. The original glucose-unit and notebook-provenance uncertainties remain documented. No clustering, commit or push belongs to this step.

## Participant summaries for clustering

```powershell
python -B notebooks/member4/test_participant_summaries.py
python -B notebooks/member4/participant_summaries.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
python -B notebooks/member4/report_participant_summaries.py
```

The original coverage/candidate plan is `reports/member4/clustering_feature_plan.json`. A separate pre-clustering redundancy refinement records why CGMacros retains three primary dimensions instead of four: SD and 15-minute change correlated above 0.90. The original plan is preserved, and the report explicitly dates this reasoning relative to candidate inspection. No cluster labels or separation scores enter feature selection.

Results are in `results/member4/clustering_features/`. All participant-linked feature, coverage/exclusion, clinical and meal-response files end in `.local.csv` and are ignored by Git. Only aggregate diagnostics and dictionaries are public candidates. The audit is `reports/member4/participant_summary_audit.md`; formulas/units are in `clustering_feature_dictionary.md`. The evidence JSON specifies the active ordered columns for each dataset and all eligibility decisions. The output manifest covers the code, plan and aggregate outputs.

Use an explicit identifier-free predictor view for the next step:

```python
import json
import pandas as pd
from participant_summaries import primary_matrix

evidence = json.load(open('reports/member4/participant_summary_evidence.json'))
active = next(d['primary_features'] for d in evidence['datasets'] if d['dataset'] == dataset)
table = pd.read_csv(f'results/member4/clustering_features/{dataset}_primary_features.local.csv',
                    dtype={'participant_id': 'string'})
X = primary_matrix(table, active)
```

Shanghai: 80 eligible participants and four features. CGMacros: 35 eligible and three features; one participant is explicitly excluded for coverage/gap criteria. Secondary measured meal-response tables exist separately for eligible participants, but they are not primary predictors. CV/IQR and the omitted CGMacros dynamics feature remain diagnostics or replacements in future sensitivity analyses. No imputation, scaling, K-Means or Agglomerative fit is performed here. Frozen active column lists, coverage decisions and recorded-clock limitations must be carried into the next step.

## Preliminary clustering candidate comparison

```powershell
python -B notebooks/member4/test_compare_clustering.py
# Freeze exact eligible inputs, feature lists and settings before fitting.
python -B notebooks/member4/compare_clustering.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work --freeze
python -B notebooks/member4/compare_clustering.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
# Verify saved labels/metrics and regenerate the comparison report without fitting.
python -B notebooks/member4/report_clustering_candidates.py
```

The saved plan is `reports/member4/clustering_candidate_plan.json`; `clustering_candidate_freeze.json` locks exact input hashes, feature order and configuration. It refuses changed freezes rather than replacing them after score inspection. Participant eligibility remains 80 Shanghai/35 CGMacros, with no new row split. Each dataset receives a separate StandardScaler fitted on its full eligible development table, with no imputation. Both algorithms use the same standardized feature space.

There are 20 candidate fits: k=2–6 for K-Means (seed 42, n_init=50) and Euclidean Ward Agglomerative Clustering on each dataset. Score CSVs include silhouette, DBI, cluster sizes, K-Means inertia and warning flags. Small-cluster thresholds are <4 Shanghai / <3 CGMacros. All candidates remain in the tables. A two-metric Pareto shortlist with size/imbalance screens supplies provisional review anchors only. Stability and final configuration selection remain separate, unfinished work.

Report: `reports/member4/clustering_preliminary_selection.md`. Results/configurations/scaling parameters: `results/member4/clustering/`. Metric plots: `results/member4/figures/*clustering_candidate_scores.png`. Participant assignments and standardized inputs end in `.local.csv` and are ignored. Candidate caches are under ignored `models/member4/clustering_candidates/`. No final-test participants or predictive errors are used. No commit, push, diagnostic classification or final model-selection claim is made by these scripts.

## Stability and final descriptive configurations

```powershell
python -B notebooks/member4/test_cluster_stability.py
python -B notebooks/member4/cluster_stability.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work --freeze
python -B notebooks/member4/cluster_stability.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
python -B notebooks/member4/select_stable_clusters.py
```

Protocol and input hashes are frozen in `reports/member4/clustering_stability_plan.json` and `clustering_stability_freeze.json`. The primary k=2 shortlist and k=3 alternatives are assessed using 50 single-start/20 multi-start K-Means seeds, 100 repeated 80% participant subsamples per candidate, five existing fold omissions, and feature/coverage scenarios. Scalers and clusterers are refitted inside each perturbation subset; labels are compared only on shared participant IDs with adjusted Rand index. Ward is always refitted on its current subset, never used to predict unseen participants.

Results: `results/member4/clustering_stability/`. All 1,196 perturbations succeeded. Report: `reports/member4/clustering_stability_selection.md`. Final configurations are `{dataset}_final_clustering_configuration.json` under reports/member4. The selected descriptive references are K-Means k=2 for each dataset, retaining 80 Shanghai/35 CGMacros participants. The frozen heuristic screen and multi-criterion ranking keep k=3 as a documented alternative and explicitly allow no endorsed solution if requirements fail. These configurations describe development patterns, not diagnoses or proof of discrete biological types.

Global tables include per-run scores/scaler statistics, summaries, decision criteria, candidate/selected aggregate profiles, between-algorithm agreement and pairwise shared-ID subsample ARI. Participant-linked perturbation/final assignments and complete-day summaries end in `.local.csv`, remain ignored, and are not public artifacts. The selection/report command verifies recorded reference and pairwise ARIs using the saved assignments without refitting. Final assignment labels refer to the original all-eligible development fit; no locked-test participant is assigned.

Complete-day sensitivity requires two dates with >=20 observed-slot hours and uses equal date weights. It recomputes the mean, weighted sample SD including between-date variation, mean within-date 15-minute absolute change and mean paired day/night contrast. This is an alternative estimand, not restoration of missing sensor coverage. No final-test predictions, commit or push are part of this stage.

## Final clustering figures and interpretation

```powershell
python -B notebooks/member4/test_clustering_visualizations.py
python -B notebooks/member4/visualize_final_clusters.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
```

The selected model/configuration/roster hashes and labels are checked before rendering. Existing fitted StandardScalers and K-Means assignments are reused; no clustering or predictive estimator is refitted or called for predictions. Only full-SVD two-component PCA is fitted for display. Its input is the standardized selected feature space, and original-space cluster centers are projected into the display. PCA never changes the cluster labels.

Five figure types per dataset are saved as PNG and SVG in `results/member4/figures/clustering_final/`: candidate silhouette/DBI curves, cluster sizes, identifier-free PCA scatter, standardized cluster-mean heatmap, and original-unit participant-feature boxplots. PCA retained variance is 83.1% Shanghai and 94.8% CGMacros. The report `reports/member4/clustering_visual_interpretation.md` describes neutral higher/lower-average glucose patterns and limitations. Aggregate profiles, PCA loadings/variance and post-selection clinical summaries are in `results/member4/clustering_visualizations/`.

Clinical descriptions are computed after fixed assignments, use participant-consistent values only, and do not feed back into cluster selection. Small categorical cells are suppressed, no hypothesis tests are run, and dataset-specific laboratory units are preserved. Exact PCA coordinates linked to IDs and clinical joins end in `.local.csv` and stay ignored. Public figures contain no ID annotations; boxplots hide individual/outlier points. The output manifest covers the reproducible scripts, report, aggregate tables and all 20 image/vector files. No commit/push or final testing is performed here.
